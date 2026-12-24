CXX = clang++
CXXFLAGS_20 = -std=c++20 -O3 -fobjc-arc
CXXFLAGS_17 = -std=c++17 -O3 -fobjc-arc
WARN_FLAGS = -Wall -Wextra
LDLIBS = -framework Metal -framework Foundation

INT4_BIN  := int4-swiglu/bench_final
GGUF_BIN  := gguf-quants/bench_gguf_quants_m4
FA_BIN    := fa-gqa/bench_fa_m4
FUSED_BIN := fused-norm-rope/bench_fused_m4

INT4_DEPS := int4-swiglu/bench_final.mm \
	int4-swiglu/common.h \
	int4-swiglu/pack_iter2.h \
	int4-swiglu/pack_iter3.h \
	int4-swiglu/iter3_tiles.metalh \
	$(wildcard int4-swiglu/kernels_iter*.metal)

GGUF_DEPS := gguf-quants/bench_gguf_quants_m4.mm \
	gguf-quants/gguf_iq2xxs_grid.inc \
	gguf-quants/gguf_quants_m4.metal

FA_DEPS := fa-gqa/bench_fa_m4.mm \
	fa-gqa/flash_attn_m4.metal

FUSED_DEPS := fused-norm-rope/bench_fused_m4.mm \
	fused-norm-rope/fused_norm_rope_m4.metal

.PHONY: all int4-swiglu gguf-quants fa-gqa fused-norm-rope \
	bench-int4 bench-gguf bench-fa bench-fused clean

all: int4-swiglu gguf-quants fa-gqa fused-norm-rope

int4-swiglu: $(INT4_BIN)
gguf-quants: $(GGUF_BIN)
fa-gqa: $(FA_BIN)
fused-norm-rope: $(FUSED_BIN)

$(INT4_BIN): $(INT4_DEPS)
	$(CXX) $(CXXFLAGS_20) $(LDLIBS) $< -o $@

$(GGUF_BIN): $(GGUF_DEPS)
	$(CXX) $(CXXFLAGS_20) $(WARN_FLAGS) $(LDLIBS) $< -o $@

$(FA_BIN): $(FA_DEPS)
	$(CXX) $(CXXFLAGS_17) $(WARN_FLAGS) $(LDLIBS) $< -o $@

$(FUSED_BIN): $(FUSED_DEPS)
	$(CXX) $(CXXFLAGS_17) $(WARN_FLAGS) $(LDLIBS) $< -o $@

bench-int4: int4-swiglu
	cd int4-swiglu && ./bench_final

bench-gguf: gguf-quants
	cd gguf-quants && ./bench_gguf_quants_m4

bench-fa: fa-gqa
	cd fa-gqa && ./bench_fa_m4

bench-fused: fused-norm-rope
	cd fused-norm-rope && ./bench_fused_m4

clean:
	$(RM) $(INT4_BIN) $(GGUF_BIN) $(FA_BIN) $(FUSED_BIN)
	$(RM) -r *.dSYM */*.dSYM
