#include <metal_stdlib>
using namespace metal;

// Row kernels use 256 threads (8 SIMD groups), each holding width/1024
// strided vectors (2, 4, 5, or 8 for D = 2048, 4096, 5120, 8192).
// For head kernels width is the per-head size instead.
constant uint width [[function_constant(0)]];
constant bool neox [[function_constant(1)]];
constant float epsilon = 1.e-5f;

struct block_q8_1 {
    half d;
    half s;
    char qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "Q8_1 ABI");

// Broadcast the second-level reduction by repeating it in every SIMD group.
// Only the first lane of each of the 8 SIMD groups publishes a partial. No second fence.
inline float row_scale(float ss, threadgroup float *partials, uint tid) {
    float part = simd_sum(ss);
    uint lane = tid & 31;
    if (lane == 0) partials[tid >> 5] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8 ? partials[lane] : 0.f);
    return rsqrt(total * (1.f / float(width)) + epsilon);
}

// One octet owns one block. The 36-byte stride and 4-byte header keep
// all payload and half2 header stores 4-byte aligned.
inline void pack_q8(float4 v, device block_q8_1 *out, uint vec) {
    float4 a = abs(v);
    float peak = max(max(a.x, a.y), max(a.z, a.w));
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 2));
    peak = max(peak, simd_shuffle_xor(peak, 4));
    float d = peak * (1.f / 127.f);
    float inv = peak > 0.f ? 127.f / peak : 0.f;
    int4 q = clamp(int4(rint(v * inv)), int4(-127), int4(127));
    int sum = q.x + q.y + q.z + q.w;
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    device block_q8_1 &b = out[vec >> 3];
    reinterpret_cast<device char4 *>(b.qs)[vec & 7] = char4(q);
    if ((vec & 7) == 0) {
        *reinterpret_cast<device half2 *>(&b.d) = half2(half(d), half(d * float(sum)));
    }
}

// All decisions about addition, storage, and packing are compile-time.
// Keeping V (half4 for FP16, float4 for FP32) in registers halves FP16
// register pressure across D=2048..8192 while deferring residual stores
// until after the reduction barrier maximizes M4 load MLP in pass 1.
template<typename V, bool Add, bool Store, bool Quant>
inline void row_op(device const V *x, device const V *w, device const V *res,
                   device V *updated, device V *y, device block_q8_1 *blocks,
                   threadgroup float *partials, uint row, uint tid) {
    constexpr uint kThreads = 256;
    const uint iters = width / (kThreads * 4);
    uint base = row * (width / 4) + tid;
    V values[8];
    float ss = 0.f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        if (j >= iters) break;
        uint i = base + j * kThreads;
        float4 h = float4(x[i]);
        if (Add) h += float4(res[i]);
        V hv = V(h);
        values[j] = hv;
        float4 hf = Add ? float4(hv) : h;
        ss += dot(hf, hf);
    }
    float scale = row_scale(ss, partials, tid);
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        if (j >= iters) break;
        uint i = base + j * kThreads;
        if (Store) updated[i] = values[j];
        float4 v = float4(values[j]) * scale * float4(w[tid + j * kThreads]);
        if (Quant) pack_q8(v, blocks, i);
        else y[i] = V(v);
    }
}

#define ROW_ARGS uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
#define DEFINE_ROWS(S, V) \
kernel void fused_rmsnorm_q8_1_##S(device const V *x [[buffer(0)]], \
    device const V *w [[buffer(1)]], device block_q8_1 *out [[buffer(2)]], ROW_ARGS) { \
    threadgroup float partials[8]; \
    row_op<V,false,false,true>(x,w,nullptr,nullptr,nullptr,out,partials,row,tid); \
} \
kernel void rmsnorm_##S(device const V *x [[buffer(0)]], \
    device const V *w [[buffer(1)]], device V *out [[buffer(2)]], ROW_ARGS) { \
    threadgroup float partials[8]; \
    row_op<V,false,false,false>(x,w,nullptr,nullptr,out,nullptr,partials,row,tid); \
} \
kernel void quantize_q8_1_##S(device const V *x [[buffer(0)]], \
    device block_q8_1 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { \
    pack_q8(float4(x[i]),out,i); \
} \
kernel void residual_add_##S(device const V *x [[buffer(0)]], device const V *r [[buffer(1)]], \
    device V *out [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
    out[i] = x[i] + r[i]; \
} \
kernel void fused_residual_add_rmsnorm_##S(device const V *x [[buffer(0)]], \
    device const V *w [[buffer(1)]], device const V *r [[buffer(2)]], \
    device V *y [[buffer(3)]], device V *h [[buffer(4)]], ROW_ARGS) { \
    threadgroup float partials[8]; \
    row_op<V,true,true,false>(x,w,r,h,y,nullptr,partials,row,tid); \
} \
kernel void fused_residual_add_rmsnorm_nostore_##S(device const V *x [[buffer(0)]], \
    device const V *w [[buffer(1)]], device const V *r [[buffer(2)]], \
    device V *y [[buffer(3)]], ROW_ARGS) { \
    threadgroup float partials[8]; \
    row_op<V,true,false,false>(x,w,r,nullptr,y,nullptr,partials,row,tid); \
}
DEFINE_ROWS(f16, half4)
DEFINE_ROWS(f32, float4)

// GQA heads are flattened Q first, then K. Each SIMD group owns a
// complete head, so the last threadgroup may safely have inactive groups.
struct HeadParams {
    uint rows, nq, nk;
    float freq_base;
};

inline float2 rotate_pair(float2 v, float angle) {
    float c;
    float s = sincos(angle, c);
    return v * c + float2(-v.y, v.x) * s;
}

// Store two pairs per vector. Split-half mode uses two half2 accesses;
// adjacent mode uses one half4 access. Both paths use the same pair order.
template<bool Split>
inline float4 load_pairs(device const half *p, uint i) {
    if (Split) {
        float2 a = float2(*reinterpret_cast<device const half2 *>(p + i));
        float2 b = float2(*reinterpret_cast<device const half2 *>(p + width/2 + i));
        return float4(a.x,b.x,a.y,b.y);
    }
    return float4(*reinterpret_cast<device const half4 *>(p + 2*i));
}
template<bool Split>
inline void save_pairs(device half *p, uint i, float4 v) {
    if (Split) {
        *reinterpret_cast<device half2 *>(p + i) = half2(v.xz);
        *reinterpret_cast<device half2 *>(p + width/2 + i) = half2(v.yw);
    } else {
        *reinterpret_cast<device half4 *>(p + 2*i) = half4(v);
    }
}

template<bool Norm, bool Rope, bool Split>
inline void head_op(device const half *src, device const half *w, device half *dst,
                    uint lane, int pos, float base) {
    float4 v[2];
    float ss = 0.f;
    #pragma unroll
    for (uint j=0; j<2; ++j) {
        if (j == 1 && width == 128) continue;
        v[j] = load_pairs<Split>(src, 2*lane + j*64);
        if (Norm) ss += dot(v[j],v[j]);
    }
    float scale = 1.f;
    if (Norm) scale = rsqrt(simd_sum(ss) / float(width) + epsilon);
    float log_step = Rope ? (-2.f * log2(base) / float(width)) : 0.f;
    float step_mul = Rope ? exp2(log_step) : 1.f;
    float f0 = Rope ? exp2(float(2 * lane) * log_step) : 0.f;
    float half_mul = (Rope && width == 256) ? exp2(64.f * log_step) : 1.f;
    #pragma unroll
    for (uint j=0; j<2; ++j) {
        if (j == 1 && width == 128) continue;
        uint i = 2*lane + j*64;
        float4 t = v[j];
        if (Norm) t *= scale * load_pairs<Split>(w,i);
        if (Rope) {
            float fx = (j == 0) ? f0 : (f0 * half_mul);
            float2 angle = float(pos) * float2(fx, fx * step_mul);
            t = float4(rotate_pair(t.xy,angle.x), rotate_pair(t.zw,angle.y));
        }
        save_pairs<Split>(dst,i,t);
    }
}

kernel void fused_qk_rmsnorm_rope_f16(
    device const half *q [[buffer(0)]], device const half *k [[buffer(1)]],
    device const half *wq [[buffer(2)]], device const half *wk [[buffer(3)]],
    device const int *positions [[buffer(4)]], device half *oq [[buffer(5)]],
    device half *ok [[buffer(6)]], constant HeadParams &p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    uint h = tid >> 5;
    bool key = h >= p.rows*p.nq;
    if (key) h -= p.rows*p.nq;
    if (key && h >= p.rows*p.nk) return;
    int pos = positions[h / (key ? p.nk : p.nq)];
    device const half *x = (key ? k : q) + h*width;
    device const half *w = key ? wk : wq;
    device half *y = (key ? ok : oq) + h*width;
    if (neox) head_op<true,true,true>(x,w,y,tid&31,pos,p.freq_base);
    else head_op<true,true,false>(x,w,y,tid&31,pos,p.freq_base);
}

kernel void head_rmsnorm_f16(device const half *x [[buffer(0)]],
    device const half *w [[buffer(1)]], device half *out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint off = (tid >> 5)*width;
    head_op<true,false,false>(x+off,w,out+off,tid&31,0,1.f);
}

kernel void rope_f16(device const half *x [[buffer(0)]],
    device const int *positions [[buffer(1)]], device half *out [[buffer(2)]],
    constant HeadParams &p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    uint h = tid >> 5, off = h*width;
    int pos = positions[h/p.nq];
    if (neox) head_op<false,true,true>(x+off,nullptr,out+off,tid&31,pos,p.freq_base);
    else head_op<false,true,false>(x+off,nullptr,out+off,tid&31,pos,p.freq_base);
}
