// src/kernels/cpu/kq_avx1.cpp - the AVX1 router dot for older CPUs (see kq_avx1.hpp).  From rwkeyes' Strata_Dirigo
// fork (MIT), its AVX1 floor.
//
// Measured on the hardware this exists for (Xeon E5-2665, 2x8 cores, AVX only) for one layer's router
// [512 experts x 5120 embeddings]: the scalar std::fma fallback it replaces took 362 ms/layer, a scalar
// mul+add 4.9 ms, and this kernel 2.6 ms - 137x, with no extra memory (the weights stay bf16).
//
// Compiled for AVX (/arch:AVX, -mavx; CMakeLists.txt sets that per source); it is only ever called behind
// cpu_avx1_ok(), so no CPU that lacks AVX can reach it.
#include "strata/kernels/cpu/kq_avx1.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#if !defined(__AVX__)
#error "kq_avx1.cpp must be compiled with AVX enabled (see the per-source flags in CMakeLists.txt)"
#endif
#if defined(__FMA__) || defined(__F16C__)
#error "kq_avx1.cpp must be compiled without FMA/F16C: it runs on CPUs (Sandy/Ivy Bridge) that lack them"
#endif

namespace strata::kernels::cpu {
namespace {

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

inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

namespace plain {
#define STRATA_USE_F16C 0
#define STRATA_KQ_AVX1_FN
#include "kq_avx1_rows.inl"
}  // namespace plain

namespace f16c {
#define STRATA_USE_F16C 1
#if defined(_MSC_VER)
#define STRATA_KQ_AVX1_FN
#else
#define STRATA_KQ_AVX1_FN __attribute__((target("f16c")))
#endif
#include "kq_avx1_rows.inl"
}  // namespace f16c

// 8 floats -> one float, the same reduction order the AVX2 kernel's hsum_float_8 uses.
inline float hsum_float_8_avx1(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 0x55));
    return _mm_cvtss_f32(lo);
}

// 8 bf16 -> 8 f32: a bf16 is the top half of its f32, so widen in 128-bit halves (AVX1 has no
// 256-bit integer ops) and shift each 32-bit lane into the high half.
inline __m256 bf16x8_to_f32x8_avx1(const uint16_t* p) {
    const __m128i v = _mm_loadu_si128((const __m128i*) p);
    const __m128i z = _mm_setzero_si128();
    const __m128 lo = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpacklo_epi16(v, z), 16));
    const __m128 hi = _mm_castsi128_ps(_mm_slli_epi32(_mm_unpackhi_epi16(v, z), 16));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

inline float bf16_val(uint16_t bits16) {
    const uint32_t bits = (uint32_t) bits16 << 16;
    float wf;
    std::memcpy(&wf, &bits, sizeof wf);
    return wf;
}

}  // namespace

void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (nt == 1) {
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            const uint16_t* wr0 = w + (size_t) (r + 0) * (size_t) cols;
            const uint16_t* wr1 = w + (size_t) (r + 1) * (size_t) cols;
            const uint16_t* wr2 = w + (size_t) (r + 2) * (size_t) cols;
            const uint16_t* wr3 = w + (size_t) (r + 3) * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 xv = _mm256_loadu_ps(x + c);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(bf16x8_to_f32x8_avx1(wr0 + c), xv));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(bf16x8_to_f32x8_avx1(wr1 + c), xv));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(bf16x8_to_f32x8_avx1(wr2 + c), xv));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(bf16x8_to_f32x8_avx1(wr3 + c), xv));
            }
            float s0 = hsum_float_8_avx1(a0), s1 = hsum_float_8_avx1(a1);
            float s2 = hsum_float_8_avx1(a2), s3 = hsum_float_8_avx1(a3);
            for (; c < cols; ++c) {
                const float xc = x[c];
                s0 += bf16_val(wr0[c]) * xc;
                s1 += bf16_val(wr1[c]) * xc;
                s2 += bf16_val(wr2[c]) * xc;
                s3 += bf16_val(wr3[c]) * xc;
            }
            out[r + 0] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 acc = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(bf16x8_to_f32x8_avx1(wr + c), _mm256_loadu_ps(x + c)));
            }
            float s = hsum_float_8_avx1(acc);
            for (; c < cols; ++c) s += bf16_val(wr[c]) * x[c];
            out[r] = s;
        }
        return;
    }
    if (nt == 2) {
        const float* x0 = x;
        const float* x1 = x + (size_t) cols;
        int r = 0;
        for (; r + 2 <= rows; r += 2) {
            const uint16_t* wr0 = w + (size_t) (r + 0) * (size_t) cols;
            const uint16_t* wr1 = w + (size_t) (r + 1) * (size_t) cols;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 x0v = _mm256_loadu_ps(x0 + c);
                const __m256 x1v = _mm256_loadu_ps(x1 + c);
                const __m256 w0v = bf16x8_to_f32x8_avx1(wr0 + c);
                const __m256 w1v = bf16x8_to_f32x8_avx1(wr1 + c);
                a00 = _mm256_add_ps(a00, _mm256_mul_ps(w0v, x0v));
                a01 = _mm256_add_ps(a01, _mm256_mul_ps(w0v, x1v));
                a10 = _mm256_add_ps(a10, _mm256_mul_ps(w1v, x0v));
                a11 = _mm256_add_ps(a11, _mm256_mul_ps(w1v, x1v));
            }
            float s00 = hsum_float_8_avx1(a00), s01 = hsum_float_8_avx1(a01);
            float s10 = hsum_float_8_avx1(a10), s11 = hsum_float_8_avx1(a11);
            for (; c < cols; ++c) {
                const float w0s = bf16_val(wr0[c]), w1s = bf16_val(wr1[c]);
                s00 += w0s * x0[c]; s01 += w0s * x1[c];
                s10 += w1s * x0[c]; s11 += w1s * x1[c];
            }
            out[r + 0] = s00;
            out[(size_t) rows + r + 0] = s01;
            out[r + 1] = s10;
            out[(size_t) rows + r + 1] = s11;
        }
        if (r < rows) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 wf = bf16x8_to_f32x8_avx1(wr + c);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(wf, _mm256_loadu_ps(x0 + c)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(wf, _mm256_loadu_ps(x1 + c)));
            }
            float s0 = hsum_float_8_avx1(a0), s1 = hsum_float_8_avx1(a1);
            for (; c < cols; ++c) {
                const float ws = bf16_val(wr[c]);
                s0 += ws * x0[c];
                s1 += ws * x1[c];
            }
            out[r] = s0;
            out[(size_t) rows + r] = s1;
        }
        return;
    }
    // each row is read once for all `nt` (<= 8) tokens
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 wf = bf16x8_to_f32x8_avx1(wr + c);
            for (int t = 0; t < nt; ++t) {
                const __m256 xv = _mm256_loadu_ps(x + (size_t) t * (size_t) cols + c);
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(wf, xv));   // no FMA on AVX1: mul, then add
            }
        }
        for (int t = 0; t < nt; ++t) {
            float s = hsum_float_8_avx1(acc[t]);
            for (int ct = c; ct < cols; ++ct) {                          // cols % 8 != 0 tail (cols % 8 == 0 today)
                s += bf16_val(wr[ct]) * x[(size_t) t * (size_t) cols + ct];
            }
            out[(size_t) t * (size_t) rows + r] = s;
        }
    }
}

bool kq128_gu_supported(int gu_type) noexcept { return gu_type == 12 || gu_type == 14; }
bool kq128_down_supported(int d_type) noexcept { return d_type == 7 || d_type == 8; }

void kq128_gu_rows(int gu_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                   const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (cpu_f16c_ok())
        f16c::gu_rows_nt(gu_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else
        plain::gu_rows_nt(gu_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq128_rows(int d_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                int nt, float* const* out, int r0, int r1) {
    if (cpu_f16c_ok())
        f16c::rows_nt(d_type, w, row_bytes, n, act, nt, out, r0, r1);
    else
        plain::rows_nt(d_type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
