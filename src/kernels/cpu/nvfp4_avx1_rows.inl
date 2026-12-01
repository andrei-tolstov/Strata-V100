// src/kernels/cpu/nvfp4_avx1_rows.inl - NVFP4 AVX1 row kernels, included twice:
//   STRATA_USE_F16C 0 -> software h2f (Sandy Bridge / STRATA_NO_F16C=1)
//   STRATA_USE_F16C 1 -> hardware F16C _mm_cvtph_ps (Ivy Bridge / Xeon E5 v2, behind cpu_f16c_ok())

STRATA_NVFP4_AVX1_FN inline float h2f_impl(uint16_t h) {
#if STRATA_USE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    return h2f_soft(h);
#endif
}

struct Acts {
    int nt = 0, nb = 0;
    const block_q8_0* y[kMaxW] = {};
    float dy[kMaxW * kMaxBlocks * 2];

    STRATA_NVFP4_AVX1_FN Acts(const void* const* act, int nt_, int nb_) : nt(nt_), nb(nb_) {
        for (int t = 0; t < nt; ++t) {
            y[t] = (const block_q8_0*) act[t];
            for (int ib = 0; ib < 2 * nb; ++ib) {
                uint16_t h;
                std::memcpy(&h, &y[t][ib].d, 2);
                dy[(size_t) t * 2 * nb + ib] = h2f_impl(h);
            }
        }
    }
};

// Decode 32 bytes (64 E2M1 codes) into four 16-byte sub-blocks v0..v3 (weights in element order, doubled)
// and magnitudes a0..a3 via 128-bit SSSE3.
STRATA_NVFP4_AVX1_FN inline void decode64(const uint8_t* qs, const __m128i kv, const __m128i m4,
                                          __m128i& v0, __m128i& v1, __m128i& v2, __m128i& v3,
                                          __m128i& a0, __m128i& a1, __m128i& a2, __m128i& a3) {
    const __m128i q0 = _mm_loadu_si128((const __m128i*) qs);
    const __m128i q1 = _mm_loadu_si128((const __m128i*) (qs + 16));
    const __m128i lo0 = _mm_shuffle_epi8(kv, _mm_and_si128(q0, m4));
    const __m128i hi0 = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q0, 4), m4));
    const __m128i lo1 = _mm_shuffle_epi8(kv, _mm_and_si128(q1, m4));
    const __m128i hi1 = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q1, 4), m4));
    v0 = _mm_unpacklo_epi64(lo0, hi0);
    v1 = _mm_unpackhi_epi64(lo0, hi0);
    v2 = _mm_unpacklo_epi64(lo1, hi1);
    v3 = _mm_unpackhi_epi64(lo1, hi1);
    a0 = _mm_sign_epi8(v0, v0);
    a1 = _mm_sign_epi8(v1, v1);
    a2 = _mm_sign_epi8(v2, v2);
    a3 = _mm_sign_epi8(v3, v3);
}

STRATA_NVFP4_AVX1_FN inline float hsum8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

STRATA_NVFP4_AVX1_FN inline void sub_scales(const uint8_t* d, __m256& u01, __m256& u23) {
    uint32_t d4;
    std::memcpy(&d4, d, sizeof d4);
    u01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(kUe4m3.v[d4 & 0xFF])),
                               _mm_set1_ps(kUe4m3.v[(d4 >> 8) & 0xFF]), 1);
    u23 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(kUe4m3.v[(d4 >> 16) & 0xFF])),
                               _mm_set1_ps(kUe4m3.v[d4 >> 24]), 1);
}

STRATA_NVFP4_AVX1_FN inline __m256 dot_block_token(
    const __m128i v0, const __m128i v1, const __m128i v2, const __m128i v3,
    const __m128i a0, const __m128i a1, const __m128i a2, const __m128i a3,
    const __m256 u01, const __m256 u23,
    const __m128i q0, const __m128i q1, const __m128i q2, const __m128i q3,
    const float* dy, const __m256 acc, const __m128i ones) {
    const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(q0, v0)), ones);
    const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(q1, v1)), ones);
    const __m128i p2 = _mm_madd_epi16(_mm_maddubs_epi16(a2, _mm_sign_epi8(q2, v2)), ones);
    const __m128i p3 = _mm_madd_epi16(_mm_maddubs_epi16(a3, _mm_sign_epi8(q3, v3)), ones);
    const __m256 f01 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(p0)), _mm_cvtepi32_ps(p1), 1);
    const __m256 f23 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(p2)), _mm_cvtepi32_ps(p3), 1);
    const __m256 s01 = _mm256_mul_ps(u01, _mm256_set1_ps(dy[0]));
    const __m256 s23 = _mm256_mul_ps(u23, _mm256_set1_ps(dy[1]));
    __m256 r = _mm256_add_ps(acc, _mm256_mul_ps(s01, f01));
    r = _mm256_add_ps(r, _mm256_mul_ps(s23, f23));
    return r;
}

template <int NT>
STRATA_NVFP4_AVX1_FN inline void row_dot(const uint8_t* row, const Acts& a, const __m128i kv, const __m128i m4,
                                         const __m128i ones, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const block_nvfp4* x = (const block_nvfp4*) row;
    const int prefetch_ahead = prefetch_distance();
    for (int ib = 0; ib < a.nb; ++ib) {
        if (prefetch_ahead > 0) _mm_prefetch((const char*) (x + ib) + prefetch_ahead, _MM_HINT_T0);
        __m128i v0, v1, v2, v3, a0, a1, a2, a3;
        decode64(x[ib].qs, kv, m4, v0, v1, v2, v3, a0, a1, a2, a3);
        __m256 u01, u23;
        sub_scales(x[ib].d, u01, u23);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* yb = a.y[t] + 2 * ib;
            const __m128i q0 = _mm_loadu_si128((const __m128i*) yb[0].qs);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (yb[0].qs + 16));
            const __m128i q2 = _mm_loadu_si128((const __m128i*) yb[1].qs);
            const __m128i q3 = _mm_loadu_si128((const __m128i*) (yb[1].qs + 16));
            const float* dy = a.dy + (size_t) t * 2 * a.nb + 2 * ib;
            acc[t] = dot_block_token(v0, v1, v2, v3, a0, a1, a2, a3, u01, u23, q0, q1, q2, q3, dy, acc[t], ones);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]);
}

STRATA_NVFP4_AVX1_FN inline void row_dot_pair(const uint8_t* row0, const uint8_t* row1, const Acts& a,
                                              const __m128i kv, const __m128i m4, const __m128i ones,
                                              float* res0, float* res1) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const block_nvfp4* x0 = (const block_nvfp4*) row0;
    const block_nvfp4* x1 = (const block_nvfp4*) row1;
    const int prefetch_ahead = prefetch_distance();
    for (int ib = 0; ib < a.nb; ++ib) {
        if (prefetch_ahead > 0) {
            _mm_prefetch((const char*) (x0 + ib) + prefetch_ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) (x1 + ib) + prefetch_ahead, _MM_HINT_T0);
        }
        const block_q8_0* yb = a.y[0] + 2 * ib;
        const __m128i q0 = _mm_loadu_si128((const __m128i*) yb[0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i*) (yb[0].qs + 16));
        const __m128i q2 = _mm_loadu_si128((const __m128i*) yb[1].qs);
        const __m128i q3 = _mm_loadu_si128((const __m128i*) (yb[1].qs + 16));
        const float* dy = a.dy + 2 * ib;
        {
            __m128i v0, v1, v2, v3, a0, a1, a2, a3;
            decode64(x0[ib].qs, kv, m4, v0, v1, v2, v3, a0, a1, a2, a3);
            __m256 u01, u23;
            sub_scales(x0[ib].d, u01, u23);
            acc0 = dot_block_token(v0, v1, v2, v3, a0, a1, a2, a3, u01, u23, q0, q1, q2, q3, dy, acc0, ones);
        }
        {
            __m128i v0, v1, v2, v3, a0, a1, a2, a3;
            decode64(x1[ib].qs, kv, m4, v0, v1, v2, v3, a0, a1, a2, a3);
            __m256 u01, u23;
            sub_scales(x1[ib].d, u01, u23);
            acc1 = dot_block_token(v0, v1, v2, v3, a0, a1, a2, a3, u01, u23, q0, q1, q2, q3, dy, acc1, ones);
        }
    }
    res0[0] = hsum8(acc0);
    res1[0] = hsum8(acc1);
}

template <int NT>
STRATA_NVFP4_AVX1_FN inline void swiglu(float* const* ff, const float* g, const float* u, int r, float sg, float su) {
    for (int t = 0; t < NT; ++t) {
        const float gs = g[t] * sg, us = u[t] * su;
        ff[t][r] = (gs / (1.f + std::exp(-gs))) * us;
    }
}

template <int NT>
STRATA_NVFP4_AVX1_FN void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, const Acts& a,
                                  float* const* ff, int r0, int r1, float sg, float su) {
    const __m128i kv = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i ones = _mm_set1_epi16(1);
    float g[NT], u[NT];
    if constexpr (NT == 1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            row_dot_pair(gr, ur, a, kv, m4, ones, g, u);
            swiglu<1>(ff, g, u, r, sg, su);
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            row_dot<NT>(gr, a, kv, m4, ones, g);
            row_dot<NT>(ur, a, kv, m4, ones, u);
            swiglu<NT>(ff, g, u, r, sg, su);
        }
    }
}

template <int NT>
STRATA_NVFP4_AVX1_FN void dot_rows(const uint8_t* w, size_t row_bytes, const Acts& a, float* const* out,
                                   int r0, int r1, float scale) {
    const __m128i kv = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i ones = _mm_set1_epi16(1);
    if constexpr (NT == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float lo[1], hi[1];
            row_dot_pair(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, a, kv, m4, ones, lo, hi);
            out[0][r] = lo[0] * scale;
            out[0][r + 1] = hi[0] * scale;
        }
        if (r < r1) {
            float res[1];
            row_dot<1>(w + (size_t) r * row_bytes, a, kv, m4, ones, res);
            out[0][r] = res[0] * scale;
        }
    } else {
        float res[NT];
        for (int r = r0; r < r1; ++r) {
            row_dot<NT>(w + (size_t) r * row_bytes, a, kv, m4, ones, res);
            for (int t = 0; t < NT; ++t) out[t][r] = res[t] * scale;
        }
    }
}

STRATA_NVFP4_AVX1_FN void gu_rows_dispatch(const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                           const void* const* act, int nt, float* const* ff, int r0, int r1,
                                           float s_gate, float s_up) {
    slices(nt, [&](int t0, int w) {
        const Acts a(act + t0, w, n / QK_NVFP4);
        float* const* f = ff + t0;
        switch (w) {
            case 1: gu_rows<1>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            default: gu_rows<8>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
        }
    });
}

STRATA_NVFP4_AVX1_FN void rows_dispatch(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                        float* const* out, int r0, int r1, float scale) {
    slices(nt, [&](int t0, int k) {
        const Acts a(act + t0, k, n / QK_NVFP4);
        float* const* o = out + t0;
        switch (k) {
            case 1: dot_rows<1>(w, row_bytes, a, o, r0, r1, scale); break;
            case 2: dot_rows<2>(w, row_bytes, a, o, r0, r1, scale); break;
            case 3: dot_rows<3>(w, row_bytes, a, o, r0, r1, scale); break;
            case 4: dot_rows<4>(w, row_bytes, a, o, r0, r1, scale); break;
            case 5: dot_rows<5>(w, row_bytes, a, o, r0, r1, scale); break;
            case 6: dot_rows<6>(w, row_bytes, a, o, r0, r1, scale); break;
            case 7: dot_rows<7>(w, row_bytes, a, o, r0, r1, scale); break;
            default: dot_rows<8>(w, row_bytes, a, o, r0, r1, scale); break;
        }
    });
}

#undef STRATA_USE_F16C
#undef STRATA_NVFP4_AVX1_FN
