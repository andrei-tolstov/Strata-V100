// src/kernels/cpu/tq_avx1.cpp - trellis expert rows (TQ2_T / TQK6 / TQK7 and pair TQP5/6/7) for AVX1 CPUs
// without AVX2 or FMA (Sandy/Ivy Bridge, Xeon E5 v1/v2).  See tq_cpu.hpp.
//
// Compiled for SSE4.2 + AVX with AVX2/FMA/F16C explicitly off (CMakeLists.txt) and reached only behind
// tq_isa_ok(TqIsa::avx1).  All integer SIMD stays in 128-bit XMM; float multiply + add avoids FMA.
#include "strata/kernels/cpu/tq_cpu.hpp"

#include "tq_states.hpp"

#include <immintrin.h>

#if !defined(__AVX__)
#error "tq_avx1.cpp must be compiled with AVX enabled (see the per-source flags in CMakeLists.txt)"
#endif
#if defined(__FMA__) || defined(__F16C__)
#error "tq_avx1.cpp must be compiled without FMA/F16C: it runs on CPUs (Sandy/Ivy Bridge) that lack them"
#endif

namespace strata::kernels::cpu::tq_detail {
namespace {

inline __m128i rows2(const long long* tab, uint32_t s0, uint32_t s1) {
    return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*) (tab + s0)),
                              _mm_loadl_epi64((const __m128i*) (tab + s1)));
}

template <int KB>
void rows_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
            int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    const long long* tab = (const long long*) tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<KB>(qs);
            __m128i wv[16];   // wv[m] = 8 int16 weights (states 2m, 2m + 1)
#if defined(__GNUC__)
#pragma GCC unroll 16
#endif
            for (int m = 0; m < 16; ++m)
                wv[m] = rows2(tab, tq_state<KB>(qs, wr, 2 * m), tq_state<KB>(qs, wr, 2 * m + 1));
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m128i* q = (const __m128i*) (a[t]->q + 128 * i);
                auto group32 = [&](int g) {
                    const __m128i a0 = _mm_add_epi32(_mm_madd_epi16(wv[4 * g + 0], _mm_load_si128(q + 4 * g + 0)),
                                                     _mm_madd_epi16(wv[4 * g + 1], _mm_load_si128(q + 4 * g + 1)));
                    const __m128i a1 = _mm_add_epi32(_mm_madd_epi16(wv[4 * g + 2], _mm_load_si128(q + 4 * g + 2)),
                                                     _mm_madd_epi16(wv[4 * g + 3], _mm_load_si128(q + 4 * g + 3)));
                    return _mm_add_epi32(a0, a1);
                };
                const __m128i s = _mm_hadd_epi32(_mm_hadd_epi32(group32(0), group32(1)),
                                                 _mm_hadd_epi32(group32(2), group32(3)));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_cvtepi32_ps(s), sc));
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

inline __m128i pairs4(const int16_t* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    const __m128i a0 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s0)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s1)));
    const __m128i a1 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s2)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s3)));
    return _mm_unpacklo_epi64(a0, a1);
}

template <int KB>
void rows_tqp_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            uint32_t st[64];
            tq_states_tqp<KB>(blk + 2, st);
            __m128i wv[16];
#if defined(__GNUC__)
#pragma GCC unroll 16
#endif
            for (int m = 0; m < 16; ++m)
                wv[m] = pairs4(tab, st[4 * m + 0], st[4 * m + 1], st[4 * m + 2], st[4 * m + 3]);
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m128i* q = (const __m128i*) (a[t]->q + 128 * i);
                auto group32 = [&](int g) {
                    const __m128i a0 = _mm_add_epi32(_mm_madd_epi16(wv[4 * g + 0], _mm_load_si128(q + 4 * g + 0)),
                                                     _mm_madd_epi16(wv[4 * g + 1], _mm_load_si128(q + 4 * g + 1)));
                    const __m128i a1 = _mm_add_epi32(_mm_madd_epi16(wv[4 * g + 2], _mm_load_si128(q + 4 * g + 2)),
                                                     _mm_madd_epi16(wv[4 * g + 3], _mm_load_si128(q + 4 * g + 3)));
                    return _mm_add_epi32(a0, a1);
                };
                const __m128i s = _mm_hadd_epi32(_mm_hadd_epi32(group32(0), group32(1)),
                                                 _mm_hadd_epi32(group32(2), group32(3)));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_cvtepi32_ps(s), sc));
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

}  // namespace

void tq_rows_avx1_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                      float* const* out, int r0, int r1) {
    if (kb == 5) rows_tqp_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_tqp_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else rows_tqp_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

void tq_rows_avx1(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
    if (kb == 8) rows_t<8>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else rows_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu::tq_detail
