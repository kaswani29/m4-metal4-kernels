#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Q and O are packed [H_kv, M, gqa_ratio, D]. KV is [H_kv, L_kv, D].
// A flat row thus has the same KV owner for a whole M * gqa_ratio run.
struct block_q8_0 { half d; char qs[32]; };
static_assert(sizeof(block_q8_0) == 34, "ggml Q8_0 ABI");
struct Params {
    int H_q, H_kv, gqa_ratio, M, L_kv, D, q_offset, num_splits, kv_split_len;
    float scale;
    int causal;
};
static_assert(sizeof(Params) == 44, "Params ABI");

// i is a multiple of four. Only the FP16 array has guaranteed half4 alignment.
// A 34-byte block can start at 2 mod 4, so use the byte-aligned packed type.
inline half4 read4(device const half *x, int i) {
    return *reinterpret_cast<device const half4 *>(x + i);
}
inline half4 read4(device const block_q8_0 *x, int i) {
    device const block_q8_0 &b = x[i >> 5];
    char4 codes = *reinterpret_cast<device const packed_char4 *>(b.qs + (i & 31));
    return half4(codes) * b.d;
}

// One independent online state per SIMD group. Each lane owns D/32 channels.
template<int D, typename KV>
inline void naive(device const half *q, device const KV *k, device const KV *v,
                  device float *out, constant Params &p, int row, int lane) {
    const int head = row / (p.M * p.gqa_ratio);
    const int pos = (row / p.gqa_ratio) % p.M;
    const int end = p.causal ? clamp(p.q_offset + pos + 1, 0, p.L_kv) : p.L_kv;
    float4 query[D/128], acc[D/128];
    #pragma unroll
    for (int j = 0; j < D/128; ++j) {
        query[j] = float4(read4(q, row * D + 128*j + 4*lane));
        acc[j] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int t = 0; t < end; ++t) {
        int base = (head * p.L_kv + t) * D + 4*lane;
        float s = 0;
        #pragma unroll
        for (int j = 0; j < D/128; ++j)
            s += dot(query[j], float4(read4(k, base + 128*j)));
        s = simd_sum(s) * p.scale;
        float next = max(m, s);
        float a = l > 0.0f ? exp(m - next) : 0.0f, b = exp(s - next);
        l = l*a + b;
        m = next;
        #pragma unroll
        for (int j = 0; j < D/128; ++j)
            acc[j] = acc[j]*a + float4(read4(v, base + 128*j))*b;
    }
    #pragma unroll
    for (int j = 0; j < D/128; ++j)
        reinterpret_cast<device float4 *>(out + row*D)[32*j + lane] =
            acc[j] * (l > 0 ? 1.0f/l : 0.0f);
}

#define FA_INPUTS(T) device half *q [[buffer(0)]], device T *k [[buffer(1)]], \
    device T *v [[buffer(2)]], device float *out [[buffer(3)]], \
    constant Params &p [[buffer(4)]]

#define NAIVE_KERNEL(NAME, T) \
kernel void NAME(FA_INPUTS(const T), uint row [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    if (p.D == 128) naive<128>(q,k,v,out,p,row,lane); \
    else            naive<256>(q,k,v,out,p,row,lane); \
}
NAIVE_KERNEL(fa_naive_fp16, half)
NAIVE_KERNEL(fa_naive_q8_0, block_q8_0)

// All optimized paths exchange maxima in log2 units. Check the mask bits
// explicitly because fast math can assume that floating-point values are finite.
constant float LOG2E = 1.4426950408889634f;
inline float weight(float score, float peak) {
    return as_type<uint>(score) == 0xff800000u ? 0.0f : fast::exp2(score-peak);
}

// Four SIMD groups stream disjoint tokens. A lane owns the same four
// channels in each 128-channel tile for all G queries in this head group.
template<int D, int G, typename KV>
inline void decode_m1(device half *q, device const KV *k, device const KV *v,
                      device float *out, constant Params &p, uint3 gid,
                      int sg, int lane, threadgroup float *scratch) {
    constexpr int chunks = D/128;
    const int head = int(gid.y), split = int(gid.z);
    const int first = int(gid.x)*G, count = min(G,p.gqa_ratio-first);
    const int row = head*p.gqa_ratio + first;
    const int begin = split*p.kv_split_len;
    const int limit = p.causal ? min(p.L_kv,p.q_offset+1) : p.L_kv;
    const int end = min(begin+p.kv_split_len,limit);
    const float scale_log2 = p.scale*LOG2E;
    half4 query[G][chunks];
    float4 acc[G][chunks];
    float m[G], l[G];
    #pragma unroll
    for (int h=0; h<G; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
        #pragma unroll
        for (int j=0; j<chunks; ++j) {
            query[h][j] = h<count ? read4(q,(row+h)*D+128*j+4*lane) : half4(0);
            acc[h][j] = 0.0f;
        }
    }
    for (int t=begin+sg; t<end; t+=4) {
        const int base = (head*p.L_kv+t)*D+4*lane;
        float scores[G];
        {
            float4 key[chunks];
            #pragma unroll
            for (int j=0; j<chunks; ++j) key[j] = float4(read4(k,base+128*j));
            #pragma unroll
            for (int h=0; h<G; ++h) {
                float score = 0.0f;
                #pragma unroll
                for (int j=0; j<chunks; ++j) score += dot(float4(query[h][j]),key[j]);
                scores[h] = simd_sum(score)*scale_log2;
            }
        }
        float4 value[chunks];
        #pragma unroll
        for (int j=0; j<chunks; ++j) value[j] = float4(read4(v,base+128*j));
        #pragma unroll
        for (int h=0; h<G; ++h) {
            float score = scores[h];
            // One of the two online softmax weights is always one.
            float w = l[h]>0.0f ? fast::exp2(-abs(score-m[h])) : 0.0f;
            float alpha = score>m[h] ? w : 1.0f;
            float beta = score>m[h] ? 1.0f : w;
            m[h] = max(m[h],score);
            l[h] = l[h]*alpha + beta;
            #pragma unroll
            for (int j=0; j<chunks; ++j)
                acc[h][j] = acc[h][j]*alpha + value[j]*beta;
        }
    }

    threadgroup float4 *numer = reinterpret_cast<threadgroup float4 *>(scratch);
    threadgroup float *maxima = scratch + 4*G*D, *den = maxima + 4*G;
    #pragma unroll
    for (int h=0; h<G; ++h) {
        const int idx = sg*G+h;
        if (lane==0) { maxima[idx] = m[h]; den[idx] = l[h]; }
        #pragma unroll
        for (int j=0; j<chunks; ++j) numer[idx*(D/4)+32*j+lane] = acc[h][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dest = out + split*p.H_q*(D+2);
    for (int h=sg; h<count; h+=4) {
        float peak = -INFINITY, sum = 0.0f;
        float4 merged[chunks];
        #pragma unroll
        for (int j=0; j<chunks; ++j) merged[j] = 0.0f;
        #pragma unroll
        for (int b=0; b<4; ++b) peak = max(peak,maxima[b*G+h]);
        #pragma unroll
        for (int b=0; b<4; ++b) {
            const int idx = b*G+h;
            float w = den[idx]>0.0f ? weight(maxima[idx],peak) : 0.0f;
            sum += w*den[idx];
            #pragma unroll
            for (int j=0; j<chunks; ++j) merged[j] += w*numer[idx*(D/4)+32*j+lane];
        }
        if (lane==0) {
            dest[p.H_q*D+row+h] = sum>0.0f ? peak : -INFINITY;
            dest[p.H_q*(D+1)+row+h] = sum;
        }
        #pragma unroll
        for (int j=0; j<chunks; ++j)
            reinterpret_cast<device float4 *>(dest+(row+h)*D)[32*j+lane] = merged[j];
    }
}

#define M1_KERNEL(NAME, T) \
kernel void NAME(FA_INPUTS(const T), uint3 gid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                 threadgroup float *scratch [[threadgroup(0)]]) { \
    if (p.D==256) decode_m1<256,4>(q,k,v,out,p,gid,sg,lane,scratch); \
    else if (p.gqa_ratio<=4) decode_m1<128,4>(q,k,v,out,p,gid,sg,lane,scratch); \
    else decode_m1<128,8>(q,k,v,out,p,gid,sg,lane,scratch); \
}
M1_KERNEL(fa_decode_m1_fp16, half)
M1_KERNEL(fa_decode_m1_q8_0, block_q8_0)

using Shape = metal::dextents<int32_t, 2>;
using RowShape = metal::dextents<int32_t, 1>;
using LocalMatrix = metal::tensor<threadgroup half, Shape, metal::tensor_inline>;
using LocalRows = metal::tensor<threadgroup float, RowShape, metal::tensor_inline>;

// Use the reduction layout's register mapping if available. The fallback
// stores one scalar per row, without assuming a lane-to-row assignment.
template<typename Matrix, typename Rows>
inline float row_value(thread Matrix &x, short i, thread Rows &r,
                       bool compatible, threadgroup float *shared) {
    if (compatible) return *r.map_iterator(x.get_iterator(i));
    return shared[x.get_multidimensional_index(i)[1]];
}

using DeviceMatrix = metal::tensor<device half, Shape, metal::tensor_inline>;
using Strides = metal::array<int32_t,2>;

// FP16 uses bounded device views. Q8_0 uses one padded shared tile for K,
// then reuses it for V after every SIMD group has finished both QK products.
template<int D, int BK, typename KV>
inline auto kv_view(device KV *x, threadgroup half *tile, int token, int width, int col) {
    if constexpr (metal::is_same_v<KV,half>)
        return DeviceMatrix(x+token*D+col, Shape(128,width), Strides{1,D});
    else
        return LocalMatrix(tile+col, Shape(128,BK), Strides{1,D+8});
}

template<int D, int BK>
inline void stage_q8(device const block_q8_0 *x, threadgroup half *tile,
                     int token, int width, int tid, int threads) {
    for (int j=tid; j<BK*(D/4); j+=threads) {
        int b = j/(D/4), col = j%(D/4)*4;
        *reinterpret_cast<threadgroup half4 *>(tile+b*(D+8)+col) =
            b<width ? read4(x,(token+b)*D+col) : half4(0);
    }
}

template<int D, int BM, int BK, bool Split, typename KV>
inline void attention(device half *q, device KV *k, device KV *v,
                      device float *out, constant Params &p, uint3 gid,
                      int tid, int threads, threadgroup half *tiles,
                      threadgroup float *rows) {
    constexpr bool staged = metal::is_same_v<KV,block_q8_0>;
    const int sg = tid / 32, lane = tid % 32, block = BM * (threads / 32);
    const int groupRows = p.M * p.gqa_ratio, total = p.H_q * p.M;
    const int head = int(gid.y), split = int(gid.z);
    const int first = int(gid.x) * block, localRow = first + sg*BM;
    const int valid = clamp(groupRows - localRow, 0, BM);
    if constexpr (!staged) { if (!valid) return; }
    const int row = head * groupRows + localRow;
    const int begin = Split ? split * p.kv_split_len : 0;
    int end = Split ? min(begin + p.kv_split_len, p.L_kv) : p.L_kv;
    // Only Q8_0 needs a common loop bound, including inactive SIMD groups.
    if (p.causal) {
        int last = staged ? min(first+block,groupRows) : localRow+valid;
        end = min(end,p.q_offset+(last-1)/p.gqa_ratio+1);
    }
    const int denseEnd = p.causal ? min(end, p.q_offset + localRow/p.gqa_ratio + 1) : end;
    const float scale_log2 = p.scale*LOG2E;
    threadgroup half *ps = tiles + (staged ? BK*(D+8) : 0) + sg*BM*BK;
    threadgroup float *mr = rows + sg*BM, *ar = mr + block;
    LocalRows maxView(mr, RowShape(BM)), factorView(ar, RowShape(BM));
    LocalMatrix P(ps, Shape(BK,BM));
    using KVMatrix = metal::conditional_t<staged,LocalMatrix,DeviceMatrix>;
    device half *query = q + min(row,total-1)*D;
    DeviceMatrix Q0(query, Shape(128,max(valid,1)), Strides{1,D});

    // The two D=256 slices retain the original row stride throughout.
    using Mode = matmul2d_descriptor::mode;
    constexpr auto qkDesc0 = matmul2d_descriptor(BM,BK,128,false,true,false,Mode::multiply);
    constexpr auto qkDesc1 = matmul2d_descriptor(BM,BK,128,false,true,false,Mode::multiply_accumulate);
    constexpr auto pvDesc = matmul2d_descriptor(BM,128,BK,false,false,false,Mode::multiply_accumulate);
    matmul2d<qkDesc0, metal::execution_simdgroup> qk0;
    matmul2d<qkDesc1, metal::execution_simdgroup> qk1;
    matmul2d<pvDesc, metal::execution_simdgroup> pv;
    auto S = qk0.template get_destination_cooperative_tensor<DeviceMatrix,KVMatrix,float>();
    auto O0 = pv.template get_destination_cooperative_tensor<LocalMatrix,KVMatrix,float>();
    // Avoid constructing a second cooperative tensor on the D=128 path.
    metal::conditional_t<D==256,decltype(O0),float> O1;
    auto m = qk0.template get_row_reduction_destination_cooperative_tensor<DeviceMatrix,KVMatrix,float>();
    auto l = qk0.template get_row_reduction_destination_cooperative_tensor<DeviceMatrix,KVMatrix,float>();
    auto r = qk0.template get_row_reduction_destination_cooperative_tensor<DeviceMatrix,KVMatrix,float>();
    auto a = qk0.template get_row_reduction_destination_cooperative_tensor<DeviceMatrix,KVMatrix,float>();
    const bool mapS = is_iterator_compatible(S,m), mapO = is_iterator_compatible(O0,a);
    #pragma unroll
    for (short i=0; i<m.get_capacity(); ++i) if (m.is_valid_element(i)) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
    }
    #pragma unroll
    for (short i=0; i<O0.get_capacity(); ++i) if (O0.is_valid_element(i)) {
        O0[i] = 0.0f;
        if constexpr (D==256) O1[i] = 0.0f;
    }

    for (int t=begin; t<end; t+=BK) {
        const int token = head*p.L_kv+t, width = min(BK,end-t);
        if constexpr (staged) {
            stage_q8<D,BK>(k,tiles,token,width,tid,threads);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (valid) {
            auto K0 = kv_view<D,BK>(k,tiles,token,width,0);
            qk0.run(Q0,K0,S);
            if constexpr (D==256) {
                DeviceMatrix Q1(query+128, Shape(128,valid), Strides{1,D});
                auto K1 = kv_view<D,BK>(k,tiles,token,width,128);
                qk1.run(Q1,K1,S);
            }
        }
        if constexpr (staged) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage_q8<D,BK>(v,tiles,token,width,tid,threads);
        }
        if (valid) {
            if (t + BK <= denseEnd) {
                // Padded query rows have no output. No coordinate lookup
                // or integer division is needed on interior key tiles.
                #pragma unroll
                for (short i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i))
                    S[i] *= scale_log2;
            } else {
                #pragma unroll
                for (short i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i)) {
                    auto xy = S.get_multidimensional_index(i);
                    int key = t + xy[0], pos = (localRow + xy[1])/p.gqa_ratio;
                    bool keep = xy[1] < valid && key < end && (!p.causal || key <= p.q_offset + pos);
                    S[i] = keep ? S[i]*scale_log2 : -INFINITY;
                }
            }
            reduce_rows(S,r,reduction_operation::max,-INFINITY);
            #pragma unroll
            for (short i=0; i<m.get_capacity(); ++i) if (m.is_valid_element(i)) {
                float next = max(m[i],r[i]);
                // Empty prefixes have no mass. Never subtract two infinities.
                a[i] = l[i] > 0.0f ? fast::exp2(m[i]-next) : 0.0f;
                m[i] = next;
            }
            if (!mapS) m.store(maxView);
            if (!mapO) a.store(factorView);
            if (!mapS || !mapO) simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (short i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i)) {
                float mx = row_value(S,i,m,mapS,mr);
                float w = weight(S[i],mx);
                S[i] = w;
                auto xy = S.get_multidimensional_index(i);
                ps[xy[1]*BK + xy[0]] = half(w);
            }
            reduce_rows(S,r,reduction_operation::sum,0.0f);
            #pragma unroll
            for (short i=0; i<l.get_capacity(); ++i) if (l.is_valid_element(i))
                l[i] = l[i]*a[i] + r[i];
            #pragma unroll
            for (short i=0; i<O0.get_capacity(); ++i) if (O0.is_valid_element(i)) {
                float alpha = row_value(O0,i,a,mapO,ar);
                O0[i] *= alpha;
                if constexpr (D==256) O1[i] *= alpha;
            }
        }
        if constexpr (staged) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            auto V0 = kv_view<D,BK>(v,tiles,token,width,0);
            pv.run(P,V0,O0);
            if constexpr (D==256) {
                auto V1 = kv_view<D,BK>(v,tiles,token,width,128);
                pv.run(P,V1,O1);
            }
        }
        if constexpr (staged) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid) return;
    // Per split: [all row numerators][all maxima][all denominators].
    device float *dest = out + split*total*(D+2);
    if constexpr (Split) {
        m.store(maxView);
        l.store(factorView);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < valid) {
            dest[total*D + row + lane] = ar[lane]>0.0f ? mr[lane] : -INFINITY;
            dest[total*(D+1) + row + lane] = ar[lane];
        }
    } else {
        #pragma unroll
        for (short i=0; i<l.get_capacity(); ++i) if (l.is_valid_element(i))
            l[i] = l[i] > 0.0f ? 1.0f/l[i] : 0.0f;
        if (!mapO) {
            l.store(factorView);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (short i=0; i<O0.get_capacity(); ++i) if (O0.is_valid_element(i)) {
            float inv = row_value(O0,i,l,mapO,ar);
            O0[i] *= inv;
            if constexpr (D==256) O1[i] *= inv;
        }
    }
    using Output = metal::tensor<device float, Shape, metal::tensor_inline>;
    Output result0(dest+row*D, Shape(128,valid), Strides{1,D});
    O0.store(result0);
    if constexpr (D==256) {
        Output result1(dest+row*D+128, Shape(128,valid), Strides{1,D});
        O1.store(result1);
    }
}

#define TILED_KERNEL(NAME, T, SPLIT, BM128, BK128, BM256, BK256) \
kernel void NAME(FA_INPUTS(T), uint3 gid [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint3 nt [[threads_per_threadgroup]], \
                 threadgroup half *tiles [[threadgroup(0)]], threadgroup float *rows [[threadgroup(1)]]) { \
    if (p.D == 128) attention<128,BM128,BK128,SPLIT>(q,k,v,out,p,gid,tid,nt.x,tiles,rows); \
    else            attention<256,BM256,BK256,SPLIT>(q,k,v,out,p,gid,tid,nt.x,tiles,rows); \
}
TILED_KERNEL(fa_decode_splitkv_fp16, half, true, 16, 64, 8, 32)
TILED_KERNEL(fa_decode_splitkv_q8_0, block_q8_0, true, 8, 32, 8, 16)
TILED_KERNEL(fa_prefill_m4_fp16, half, false, 16, 64, 8, 32)
TILED_KERNEL(fa_prefill_m4_q8_0, block_q8_0, false, 16, 32, 8, 32)

// Each lane loads one split's statistics per round. Broadcast the stable
// weight to the lanes holding the channels of the same output row.
template<int D>
inline void merge_splits(device const float *partials, device float *out,
                         constant Params &p, int row, int lane) {
    int n = p.H_q*p.M, pitch = n*(D+2);
    float4 acc[D/128];
    #pragma unroll
    for (int j=0; j<D/128; ++j) acc[j] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int s=0; s<p.num_splits; s+=32) {
        int i = (s+lane)*pitch + n*D + row;
        float mx = s+lane < p.num_splits ? partials[i] : -INFINITY;
        float den = s+lane < p.num_splits ? partials[i+n] : 0.0f;
        float next = max(m,simd_max(mx));
        if (!simd_any(den>0.0f)) continue;
        float a = l>0.0f ? fast::exp2(m-next) : 0.0f;
        float w = den>0.0f ? weight(mx,next) : 0.0f;
        l = l*a + simd_sum(den*w);
        m = next;
        #pragma unroll
        for (int j=0; j<D/128; ++j) acc[j] *= a;
        for (int b=0; b<min(32,p.num_splits-s); ++b) {
            float f = simd_shuffle(w,ushort(b));
            device const float4 *src = reinterpret_cast<device const float4 *>(
                partials + (s+b)*pitch + row*D);
            #pragma unroll
            for (int j=0; j<D/128; ++j) acc[j] += f*src[j*32+lane];
        }
    }
    #pragma unroll
    for (int j=0; j<D/128; ++j)
        reinterpret_cast<device float4 *>(out + row*D)[j*32+lane] =
            acc[j] * (l > 0.0f ? 1.0f/l : 0.0f);
}

kernel void fa_splitkv_reduce(device const float *partials [[buffer(0)]],
                              device float *out [[buffer(3)]], constant Params &p [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (p.D == 128) merge_splits<128>(partials,out,p,row,lane);
    else            merge_splits<256>(partials,out,p,row,lane);
}
