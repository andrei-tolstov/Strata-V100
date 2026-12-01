// src/kernels/cpu/nvfp4_avx1.cpp - see include/strata/kernels/cpu/nvfp4_avx1.hpp.
#include "strata/kernels/cpu/nvfp4_avx1.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(__AVX__)
#error "nvfp4_avx1.cpp must be compiled with AVX enabled (see the per-source flags in CMakeLists.txt)"
#endif
#if defined(__FMA__) || defined(__F16C__)
#error "nvfp4_avx1.cpp must be compiled without FMA/F16C: it runs on CPUs (Sandy/Ivy Bridge) that lack them"
#endif

namespace strata::kernels::cpu {
namespace {

constexpr float pow2i(int e) {
    float r = 1.0f;
    for (; e > 0; --e) r *= 2.0f;
    for (; e < 0; ++e) r *= 0.5f;
    return r;
}

struct Ue4m3Table {
    float v[256];
    constexpr Ue4m3Table() : v() {
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) { v[x] = 0.0f; continue; }
            const int e = (x >> 3) & 0xF, m = x & 0x7;
            const float raw = e == 0 ? (float) m * pow2i(-9) : (1.0f + (float) m / 8.0f) * pow2i(e - 7);
            v[x] = raw * 0.5f;
        }
    }
};
constexpr Ue4m3Table kUe4m3;

inline int prefetch_distance() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NVFP4_PREFETCH");
        return e ? std::atoi(e) : 2048;
    }();
    return v;
}

inline float h2f_soft(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

constexpr int kMaxBlocks = 64;
constexpr int kMaxW = 8;

template <typename F>
inline void slices(int nt, F&& run) {
    const int k = (nt + kMaxW - 1) / kMaxW;
    for (int i = 0, t0 = 0; i < k; ++i) {
        const int w = nt / k + (i < nt % k ? 1 : 0);
        run(t0, w);
        t0 += w;
    }
}

namespace plain {
#define STRATA_USE_F16C 0
#define STRATA_NVFP4_AVX1_FN
#include "nvfp4_avx1_rows.inl"
}  // namespace plain

namespace f16c {
#define STRATA_USE_F16C 1
#if defined(_MSC_VER)
#define STRATA_NVFP4_AVX1_FN
#else
#define STRATA_NVFP4_AVX1_FN __attribute__((target("f16c")))
#endif
#include "nvfp4_avx1_rows.inl"
}  // namespace f16c

}  // namespace

bool nvfp4_128_fits(int n) noexcept { return n % QK_NVFP4 == 0 && n / QK_NVFP4 <= kMaxBlocks; }

void nvfp4_128_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float s_gate, float s_up) {
    if (cpu_f16c_ok())
        f16c::gu_rows_dispatch(blob, gu_row, up_off, n, act, nt, ff, r0, r1, s_gate, s_up);
    else
        plain::gu_rows_dispatch(blob, gu_row, up_off, n, act, nt, ff, r0, r1, s_gate, s_up);
}

void nvfp4_128_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1, float scale) {
    if (cpu_f16c_ok())
        f16c::rows_dispatch(w, row_bytes, n, act, nt, out, r0, r1, scale);
    else
        plain::rows_dispatch(w, row_bytes, n, act, nt, out, r0, r1, scale);
}

}  // namespace strata::kernels::cpu
