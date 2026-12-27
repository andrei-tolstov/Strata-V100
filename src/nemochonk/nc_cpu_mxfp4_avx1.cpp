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

// ============================================================================
// Fast AVX1 + SSSE3 + SSE4.1 K-Quant / Q8_0 CPU Activation Quantizer & Multi-Token Row Dots
// Strictly NO AVX2, NO FMA, NO F16C instructions (safe on Sandy/Ivy Bridge Xeon E5 v1/v2).
// ============================================================================
#if defined(__AVX__)
namespace {

inline uint16_t rd_u16_avx1(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline void k4_scale_min_avx1(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

inline int hsum128_epi32_sse(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Dot product of 16 unsigned bytes u[0..15] and 16 signed bytes s[0..15] -> int32 (SSSE3 + SSE2)
inline int dot_u8s8_16_sse(__m128i u, __m128i s) noexcept {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i p16  = _mm_maddubs_epi16(u, s);
    return hsum128_epi32_sse(_mm_madd_epi16(p16, ones));
}

// Dot product of 32 unsigned bytes (lo16, hi16) and 32 signed bytes at a_qs[0..31] -> int32
inline int dot_u8s8_32_sse(__m128i u_lo, __m128i u_hi, const int8_t* a_qs) noexcept {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i a_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_qs));
    const __m128i a_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_qs + 16));
    const __m128i s32  = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(u_lo, a_lo), ones),
                                       _mm_madd_epi16(_mm_maddubs_epi16(u_hi, a_hi), ones));
    return hsum128_epi32_sse(s32);
}

// Dot product of 32 signed bytes (qw_lo, qw_hi; precomputed abs aw_lo, aw_hi) and a_qs[0..31] -> int32
inline int dot_s8s8_32_sse(__m128i qw_lo, __m128i qw_hi, __m128i aw_lo, __m128i aw_hi, const int8_t* a_qs) noexcept {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i a_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_qs));
    const __m128i a_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_qs + 16));
    const __m128i p_lo = _mm_maddubs_epi16(aw_lo, _mm_sign_epi8(a_lo, qw_lo));
    const __m128i p_hi = _mm_maddubs_epi16(aw_hi, _mm_sign_epi8(a_hi, qw_hi));
    return hsum128_epi32_sse(_mm_add_epi32(_mm_madd_epi16(p_lo, ones), _mm_madd_epi16(p_hi, ones)));
}

}  // namespace
#endif

void nc_quant_f32_to_q8_1_avx1_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX__)
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    const __m128i vzero128 = _mm_setzero_si128();
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  vzero128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), vzero128);
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));

        // Extract 128-bit halves using AVX1 _mm256_extractf128_si256 (NOT AVX2 extracti128)
        __m128i i0_lo = _mm256_castsi256_si128(i0), i0_hi = _mm256_extractf128_si256(i0, 1);
        __m128i i1_lo = _mm256_castsi256_si128(i1), i1_hi = _mm256_extractf128_si256(i1, 1);
        __m128i i2_lo = _mm256_castsi256_si128(i2), i2_hi = _mm256_extractf128_si256(i2, 1);
        __m128i i3_lo = _mm256_castsi256_si128(i3), i3_hi = _mm256_extractf128_si256(i3, 1);

        __m128i s128 = _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(i0_lo, i0_hi), _mm_add_epi32(i1_lo, i1_hi)),
                                     _mm_add_epi32(_mm_add_epi32(i2_lo, i2_hi), _mm_add_epi32(i3_lo, i3_hi)));
        const int sum_q = hsum128_epi32_sse(s128);

        __m128i p01 = _mm_packs_epi32(i0_lo, i0_hi);
        __m128i p23 = _mm_packs_epi32(i1_lo, i1_hi);
        __m128i p45 = _mm_packs_epi32(i2_lo, i2_hi);
        __m128i p67 = _mm_packs_epi32(i3_lo, i3_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum_q);
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q8_0_row_multi_tok_avx1_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int nb = K >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
        float acc[8] = {};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + static_cast<size_t>(b) * 34u;
            if (b + 2 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 68u), _MM_HINT_T0);
            }
            const float dw = nc_dq::fp16_to_f32(rd_u16_avx1(p));
            const __m128i qw_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            const __m128i qw_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 18));
            const __m128i aw_lo = _mm_abs_epi8(qw_lo);
            const __m128i aw_hi = _mm_abs_epi8(qw_hi);
            for (int m = 0; m < n_tok; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[t0 + m][b];
                const int dot = dot_s8s8_32_sse(qw_lo, qw_hi, aw_lo, aw_hi, a.qs);
                acc[m] += (dw * a.d) * static_cast<float>(dot);
            }
        }
        for (int m = 0; m < n_tok; ++m) out_m[t0 + m] = acc[m];
    }
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q4k_row_multi_tok_avx1_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int nsb = K >> 8;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
        float acc[8] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + static_cast<size_t>(sb) * 144u;
            if (sb + 1 < nsb) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 144u), _MM_HINT_T0);
            }
            const float d    = nc_dq::fp16_to_f32(rd_u16_avx1(p));
            const float dmin = nc_dq::fp16_to_f32(rd_u16_avx1(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;

            __m128i w_lo[8], w_hi[8];
            float ds[8], mn[8];
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                k4_scale_min_avx1(2 * g,     sc, sc0, m0);
                k4_scale_min_avx1(2 * g + 1, sc, sc1, m1);
                ds[2 * g]     = d * static_cast<float>(sc0); mn[2 * g]     = dmin * static_cast<float>(m0);
                ds[2 * g + 1] = d * static_cast<float>(sc1); mn[2 * g + 1] = dmin * static_cast<float>(m1);
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * g));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * g + 16));
                w_lo[2 * g]     = _mm_and_si128(r0, m4);
                w_hi[2 * g]     = _mm_and_si128(r1, m4);
                w_lo[2 * g + 1] = _mm_and_si128(_mm_srli_epi16(r0, 4), m4);
                w_hi[2 * g + 1] = _mm_and_si128(_mm_srli_epi16(r1, 4), m4);
            }
            for (int m = 0; m < n_tok; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[t0 + m] + (sb << 3);
                float s = acc[m];
                for (int j = 0; j < 8; ++j) {
                    const int dot = dot_u8s8_32_sse(w_lo[j], w_hi[j], a[j].qs);
                    s += (ds[j] * a[j].d) * static_cast<float>(dot) - mn[j] * a[j].s;
                }
                acc[m] = s;
            }
        }
        for (int m = 0; m < n_tok; ++m) out_m[t0 + m] = acc[m];
    }
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx1_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int nsb = K >> 8;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m1 = _mm_set1_epi8(0x01);
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
        float acc[8] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + static_cast<size_t>(sb) * 176u;
            if (sb + 1 < nsb) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 176u), _MM_HINT_T0);
            }
            const float d    = nc_dq::fp16_to_f32(rd_u16_avx1(p));
            const float dmin = nc_dq::fp16_to_f32(rd_u16_avx1(p + 2));
            const uint8_t* sc = p + 4;
            const __m128i qh_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
            const __m128i qh_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
            const uint8_t* qs = p + 48;

            __m128i w_lo[8], w_hi[8];
            float ds[8], mn[8];
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1v;
                k4_scale_min_avx1(2 * g,     sc, sc0, m0);
                k4_scale_min_avx1(2 * g + 1, sc, sc1, m1v);
                ds[2 * g]     = d * static_cast<float>(sc0); mn[2 * g]     = dmin * static_cast<float>(m0);
                ds[2 * g + 1] = d * static_cast<float>(sc1); mn[2 * g + 1] = dmin * static_cast<float>(m1v);
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * g));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 32 * g + 16));
                const __m128i h0_lo = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_lo, 2 * g), m1), 4);
                const __m128i h0_hi = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_hi, 2 * g), m1), 4);
                const __m128i h1_lo = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_lo, 2 * g + 1), m1), 4);
                const __m128i h1_hi = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_hi, 2 * g + 1), m1), 4);
                w_lo[2 * g]     = _mm_or_si128(_mm_and_si128(r0, m4), h0_lo);
                w_hi[2 * g]     = _mm_or_si128(_mm_and_si128(r1, m4), h0_hi);
                w_lo[2 * g + 1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), m4), h1_lo);
                w_hi[2 * g + 1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), m4), h1_hi);
            }
            for (int m = 0; m < n_tok; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[t0 + m] + (sb << 3);
                float s = acc[m];
                for (int j = 0; j < 8; ++j) {
                    const int dot = dot_u8s8_32_sse(w_lo[j], w_hi[j], a[j].qs);
                    s += (ds[j] * a[j].d) * static_cast<float>(dot) - mn[j] * a[j].s;
                }
                acc[m] = s;
            }
        }
        for (int m = 0; m < n_tok; ++m) out_m[t0 + m] = acc[m];
    }
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx1_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int nsb = K >> 8;
    const __m128i m4   = _mm_set1_epi8(0x0F);
    const __m128i m3   = _mm_set1_epi8(0x03);
    const __m128i bias = _mm_set1_epi8(32);
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
        float acc[8] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + static_cast<size_t>(sb) * 210u;
            if (sb + 1 < nsb) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 210u), _MM_HINT_T0);
            }
            const float d = nc_dq::fp16_to_f32(rd_u16_avx1(p + 208));
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

            __m128i q_lo[8], q_hi[8], a_lo[8], a_hi[8];
            for (int n = 0; n < 2; ++n) {
                const __m128i ql0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 64 * n));
                const __m128i ql0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 64 * n + 16));
                const __m128i ql1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 64 * n + 32));
                const __m128i ql1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 64 * n + 48));
                const __m128i qh_lo  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 128 + 32 * n));
                const __m128i qh_hi  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 128 + 32 * n + 16));

                q_lo[4 * n + 0] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0_lo, m4),
                    _mm_slli_epi16(_mm_and_si128(qh_lo, m3), 4)), bias);
                q_hi[4 * n + 0] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0_hi, m4),
                    _mm_slli_epi16(_mm_and_si128(qh_hi, m3), 4)), bias);
                q_lo[4 * n + 1] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1_lo, m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_lo, 2), m3), 4)), bias);
                q_hi[4 * n + 1] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1_hi, m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_hi, 2), m3), 4)), bias);
                q_lo[4 * n + 2] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0_lo, 4), m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_lo, 4), m3), 4)), bias);
                q_hi[4 * n + 2] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0_hi, 4), m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_hi, 4), m3), 4)), bias);
                q_lo[4 * n + 3] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1_lo, 4), m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_lo, 6), m3), 4)), bias);
                q_hi[4 * n + 3] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1_hi, 4), m4),
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_hi, 6), m3), 4)), bias);
            }
            for (int b = 0; b < 8; ++b) {
                a_lo[b] = _mm_abs_epi8(q_lo[b]);
                a_hi[b] = _mm_abs_epi8(q_hi[b]);
            }
            for (int m = 0; m < n_tok; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[t0 + m] + (sb << 3);
                float s = acc[m];
                for (int b = 0; b < 8; ++b) {
                    const __m128i aq_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[b].qs));
                    const __m128i aq_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[b].qs + 16));
                    const int lo16 = dot_u8s8_16_sse(a_lo[b], _mm_sign_epi8(aq_lo, q_lo[b]));
                    const int hi16 = dot_u8s8_16_sse(a_hi[b], _mm_sign_epi8(aq_hi, q_hi[b]));
                    s += (d * a[b].d) * static_cast<float>(static_cast<int>(sc[2 * b]) * lo16 +
                                                           static_cast<int>(sc[2 * b + 1]) * hi16);
                }
                acc[m] = s;
            }
        }
        for (int m = 0; m < n_tok; ++m) out_m[t0 + m] = acc[m];
    }
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx1_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX__)
    const int nsb = K >> 8;
    const __m128i m3   = _mm_set1_epi8(0x03);
    const __m128i m1   = _mm_set1_epi8(0x01);
    const __m128i four = _mm_set1_epi8(4);
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
        float acc[8] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + static_cast<size_t>(sb) * 110u;
            if (sb + 1 < nsb) {
                _mm_prefetch(reinterpret_cast<const char*>(p + 110u), _MM_HINT_T0);
            }
            const __m128i hm_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i hm_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
            const uint8_t* sc_raw = p + 96;
            const float d = nc_dq::fp16_to_f32(rd_u16_avx1(p + 108));
            int sc[16];
            for (int t = 0; t < 16; ++t) {
                const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
                const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            __m128i q_lo[8], q_hi[8], a_lo[8], a_hi[8];
            for (int n = 0; n < 2; ++n) {
                const __m128i qs_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32 + 32 * n));
                const __m128i qs_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32 + 32 * n + 16));
                for (int k = 0; k < 4; ++k) {
                    const __m128i lo2_lo = _mm_and_si128(_mm_srli_epi16(qs_lo, 2 * k), m3);
                    const __m128i lo2_hi = _mm_and_si128(_mm_srli_epi16(qs_hi, 2 * k), m3);
                    const __m128i hb_lo  = _mm_and_si128(_mm_srli_epi16(hm_lo, 4 * n + k), m1);
                    const __m128i hb_hi  = _mm_and_si128(_mm_srli_epi16(hm_hi, 4 * n + k), m1);
                    const __m128i sub_lo = _mm_and_si128(_mm_slli_epi16(_mm_xor_si128(hb_lo, m1), 2), four);
                    const __m128i sub_hi = _mm_and_si128(_mm_slli_epi16(_mm_xor_si128(hb_hi, m1), 2), four);
                    q_lo[4 * n + k] = _mm_sub_epi8(lo2_lo, sub_lo);
                    q_hi[4 * n + k] = _mm_sub_epi8(lo2_hi, sub_hi);
                    a_lo[4 * n + k] = _mm_abs_epi8(q_lo[4 * n + k]);
                    a_hi[4 * n + k] = _mm_abs_epi8(q_hi[4 * n + k]);
                }
            }
            for (int m = 0; m < n_tok; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[t0 + m] + (sb << 3);
                float s = acc[m];
                for (int b = 0; b < 8; ++b) {
                    const __m128i aq_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[b].qs));
                    const __m128i aq_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[b].qs + 16));
                    const int lo16 = dot_u8s8_16_sse(a_lo[b], _mm_sign_epi8(aq_lo, q_lo[b]));
                    const int hi16 = dot_u8s8_16_sse(a_hi[b], _mm_sign_epi8(aq_hi, q_hi[b]));
                    s += (d * a[b].d) * static_cast<float>(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
                }
                acc[m] = s;
            }
        }
        for (int m = 0; m < n_tok; ++m) out_m[t0 + m] = acc[m];
    }
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_f32_to_bf16_avx1_impl(const float* src, uint16_t* dst, size_t n) noexcept {
#if defined(__AVX__)
    size_t i = 0;
    const __m128i v_abs_mask = _mm_set1_epi32(0x7FFFFFFF);
    const __m128i v_exp_mask = _mm_set1_epi32(0x7F800000);
    const __m128i v_round    = _mm_set1_epi32(0x7FFF);
    const __m128i v_one      = _mm_set1_epi32(1);
    const __m128i v_qnan     = _mm_set1_epi32(0x0040);
    for (; i + 8 <= n; i += 8) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 4));

        const __m128i is_nan0 = _mm_cmpgt_epi32(_mm_and_si128(v0, v_abs_mask), v_exp_mask);
        const __m128i hi0     = _mm_srli_epi32(v0, 16);
        const __m128i rnd0    = _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(v0, v_round), _mm_and_si128(hi0, v_one)), 16);
        const __m128i res0    = _mm_blendv_epi8(rnd0, _mm_or_si128(hi0, v_qnan), is_nan0);

        const __m128i is_nan1 = _mm_cmpgt_epi32(_mm_and_si128(v1, v_abs_mask), v_exp_mask);
        const __m128i hi1     = _mm_srli_epi32(v1, 16);
        const __m128i rnd1    = _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(v1, v_round), _mm_and_si128(hi1, v_one)), 16);
        const __m128i res1    = _mm_blendv_epi8(rnd1, _mm_or_si128(hi1, v_qnan), is_nan1);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(res0, res1));
    }
    for (; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
    }
#else
    (void)src; (void)dst; (void)n;
#endif
}

}  // namespace strata::nemochonk
