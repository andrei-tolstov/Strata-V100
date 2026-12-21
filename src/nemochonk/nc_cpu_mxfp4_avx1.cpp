// src/nemochonk/nc_cpu_mxfp4_avx1.cpp - Isolated AVX1 + SSSE3 + SSE4.1 translation unit for MXFP4 CPU experts.
// Compiled ONLY on x86_64 with -mavx -msse4.1 -mssse3 -mno-avx2 -mno-fma -mno-f16c (/arch:AVX on MSVC).
// Zero static initializers; called strictly behind runtime CPUID check (nc_cpu_has_avx1()).
#include "nc_cpu_mxfp4.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX__)
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX__)
namespace {

inline float hsum256_ps_avx1(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float e8m0_to_f32_avx1(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Convert 8 signed bytes in the low 64 bits of `v` into 8 FP32 lanes in __m256 (SSE4.1 + AVX1, no AVX2).
inline __m256 cvt_i8x8_to_f32x8_avx1(__m128i v) noexcept {
    __m128i lo4 = _mm_cvtepi8_epi32(v);
    __m128i hi4 = _mm_cvtepi8_epi32(_mm_srli_si128(v, 4));
    __m128 flo = _mm_cvtepi32_ps(lo4);
    __m128 fhi = _mm_cvtepi32_ps(hi4);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(flo), fhi, 1);
}

// Unpack 16 bytes (32 MXFP4 nibbles) into 4 x __m256 FP32 vectors (2x scaled signed values).
inline void unpack_mxfp4_block32_avx1(const uint8_t* p16, const __m128i lut_2x, const __m128i mask_lo,
                                      __m256& w0, __m256& w1, __m256& w2, __m256& w3) noexcept {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    __m128i lo_nib = _mm_and_si128(raw, mask_lo);
    __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

    __m128i v_lo = _mm_shuffle_epi8(lut_2x, lo_nib);
    __m128i v_hi = _mm_shuffle_epi8(lut_2x, hi_nib);

    // Match nc_cpu_mxfp4_avx2.cpp interleaved nibble layout: byte i -> elem 2*i (lo), 2*i+1 (hi)
    __m128i q0 = _mm_unpacklo_epi8(v_lo, v_hi);
    __m128i q1 = _mm_unpackhi_epi8(v_lo, v_hi);
    w0 = cvt_i8x8_to_f32x8_avx1(q0);
    w1 = cvt_i8x8_to_f32x8_avx1(_mm_srli_si128(q0, 8));
    w2 = cvt_i8x8_to_f32x8_avx1(q1);
    w3 = cvt_i8x8_to_f32x8_avx1(_mm_srli_si128(q1, 8));
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx1_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx1(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        __m256 w0, w1, w2, w3;
        unpack_mxfp4_block32_avx1(packed_row + (b << 4), lut_2x, mask_lo, w0, w1, w2, w3);

        const float* xb = x + (b << 5);
        __m256 bsum = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
        bsum = _mm256_add_ps(bsum, _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8)));
        bsum = _mm256_add_ps(bsum, _mm256_mul_ps(w2, _mm256_loadu_ps(xb + 16)));
        bsum = _mm256_add_ps(bsum, _mm256_mul_ps(w3, _mm256_loadu_ps(xb + 24)));
        total_acc = _mm256_add_ps(total_acc, _mm256_mul_ps(bsum, vscale));
    }
    return hsum256_ps_avx1(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx1_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const uint8_t* p0 = packed_base;
    const uint8_t* p1 = packed_base + packed_stride;
    const uint8_t* p2 = packed_base + 2 * packed_stride;
    const uint8_t* p3 = packed_base + 3 * packed_stride;
    const uint8_t* s0 = scale_base;
    const uint8_t* s1 = scale_base + scale_stride;
    const uint8_t* s2 = scale_base + 2 * scale_stride;
    const uint8_t* s3 = scale_base + 3 * scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        __m256 x0 = _mm256_loadu_ps(xb + 0);
        __m256 x1 = _mm256_loadu_ps(xb + 8);
        __m256 x2 = _mm256_loadu_ps(xb + 16);
        __m256 x3 = _mm256_loadu_ps(xb + 24);
        const size_t boff = static_cast<size_t>(b) << 4;

        auto accum_row = [&](const uint8_t* p, uint8_t e, __m256& acc) {
            if (e == 0) return;
            __m256 w0, w1, w2, w3;
            unpack_mxfp4_block32_avx1(p + boff, lut_2x, mask_lo, w0, w1, w2, w3);
            __m256 s = _mm256_mul_ps(w0, x0);
            s = _mm256_add_ps(s, _mm256_mul_ps(w1, x1));
            s = _mm256_add_ps(s, _mm256_mul_ps(w2, x2));
            s = _mm256_add_ps(s, _mm256_mul_ps(w3, x3));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s, _mm256_set1_ps(0.5f * e8m0_to_f32_avx1(e))));
        };

        accum_row(p0, s0[b], acc0);
        accum_row(p1, s1[b], acc1);
        accum_row(p2, s2[b], acc2);
        accum_row(p3, s3[b], acc3);
    }

    out4[0] = hsum256_ps_avx1(acc0);
    out4[1] = hsum256_ps_avx1(acc1);
    out4[2] = hsum256_ps_avx1(acc2);
    out4[3] = hsum256_ps_avx1(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride;
    (void)x; (void)K; out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx1_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    const int n_tok = cnt <= 8 ? cnt : 8;
    for (int m = 0; m < n_tok; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vscale = _mm256_set1_ps(0.5f * e8m0_to_f32_avx1(e));
        __m256 w0, w1, w2, w3;
        unpack_mxfp4_block32_avx1(packed_row + (b << 4), lut_2x, mask_lo, w0, w1, w2, w3);
        w0 = _mm256_mul_ps(w0, vscale);
        w1 = _mm256_mul_ps(w1, vscale);
        w2 = _mm256_mul_ps(w2, vscale);
        w3 = _mm256_mul_ps(w3, vscale);

        const size_t xoff = static_cast<size_t>(b) << 5;
        for (int m = 0; m < n_tok; ++m) {
            const float* xb = x_ptrs[m] + xoff;
            __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
            s = _mm256_add_ps(s, _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8)));
            s = _mm256_add_ps(s, _mm256_mul_ps(w2, _mm256_loadu_ps(xb + 16)));
            s = _mm256_add_ps(s, _mm256_mul_ps(w3, _mm256_loadu_ps(xb + 24)));
            acc[m] = _mm256_add_ps(acc[m], s);
        }
    }
    for (int m = 0; m < n_tok; ++m) out_m[m] = hsum256_ps_avx1(acc[m]);
    for (int m = n_tok; m < cnt; ++m) out_m[m] = nc_mxfp4_dot_f32_avx1_impl(packed_row, scale_row, x_ptrs[m], K);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

}  // namespace strata::nemochonk
