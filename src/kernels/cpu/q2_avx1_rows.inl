// src/kernels/cpu/q2_avx1_rows.inl - Q2_0 AVX1 row kernels, included twice:
//   STRATA_USE_F16C 0 -> software h2f (Sandy Bridge / STRATA_NO_F16C=1)
//   STRATA_USE_F16C 1 -> hardware F16C _mm_cvtph_ps (Ivy Bridge / Xeon E5 v2, behind cpu_f16c_ok())

STRATA_Q2_AVX1_FN inline float h2f_impl(uint16_t h) {
#if STRATA_USE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    return h2f_soft(h);
#endif
}

template <int NT>
STRATA_Q2_AVX1_FN inline void row_multi(const uint8_t* row, const ActQ* const* a, int nblocks, float* res) {
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        const float d = h2f_impl((uint16_t) (blk[0] | (blk[1] << 8)));
        __m128i v0, v1, v2, v3;
        unpack64(blk + 2, v0, v1, v2, v3);
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = a[t]->q + b * 64;
            const __m128i s0a = dot4(v0, _mm_loadu_si128((const __m128i*) q));
            const __m128i s0b = dot4(v1, _mm_loadu_si128((const __m128i*) (q + 16)));
            const __m128i s1a = dot4(v2, _mm_loadu_si128((const __m128i*) (q + 32)));
            const __m128i s1b = dot4(v3, _mm_loadu_si128((const __m128i*) (q + 48)));
            const __m256 s0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(s0a)), _mm_cvtepi32_ps(s0b), 1);
            const __m256 s1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(s1a)), _mm_cvtepi32_ps(s1b), 1);
            acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_set1_ps(d * a[t]->scale[2 * b]), s0));
            acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), s1));
            corr[t] += d * (a[t]->hx[2 * b] + a[t]->hx[2 * b + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
        res[t] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s))) - corr[t];
    }
}

STRATA_Q2_AVX1_FN inline void row_pair_nt1(const uint8_t* row0, const uint8_t* row1, const ActQ* a0, int nblocks,
                                          float& out0, float& out1) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float corr0 = 0.f, corr1 = 0.f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk0 = row0 + (size_t) b * 18;
        const uint8_t* blk1 = row1 + (size_t) b * 18;
        const float d0 = h2f_impl((uint16_t) (blk0[0] | (blk0[1] << 8)));
        const float d1 = h2f_impl((uint16_t) (blk1[0] | (blk1[1] << 8)));
        const int8_t* q = a0->q + b * 64;
        const __m128i q0 = _mm_loadu_si128((const __m128i*) q);
        const __m128i q1 = _mm_loadu_si128((const __m128i*) (q + 16));
        const __m128i q2 = _mm_loadu_si128((const __m128i*) (q + 32));
        const __m128i q3 = _mm_loadu_si128((const __m128i*) (q + 48));
        const float sc0 = a0->scale[2 * b], sc1 = a0->scale[2 * b + 1];
        const float hx_sum = a0->hx[2 * b] + a0->hx[2 * b + 1];

        __m128i v0, v1, v2, v3;
        unpack64(blk0 + 2, v0, v1, v2, v3);
        const __m256 r0s0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(dot4(v0, q0))),
                                                 _mm_cvtepi32_ps(dot4(v1, q1)), 1);
        const __m256 r0s1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(dot4(v2, q2))),
                                                 _mm_cvtepi32_ps(dot4(v3, q3)), 1);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_set1_ps(d0 * sc0), r0s0));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_set1_ps(d0 * sc1), r0s1));
        corr0 += d0 * hx_sum;

        unpack64(blk1 + 2, v0, v1, v2, v3);
        const __m256 r1s0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(dot4(v0, q0))),
                                                 _mm_cvtepi32_ps(dot4(v1, q1)), 1);
        const __m256 r1s1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(dot4(v2, q2))),
                                                 _mm_cvtepi32_ps(dot4(v3, q3)), 1);
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_set1_ps(d1 * sc0), r1s0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_set1_ps(d1 * sc1), r1s1));
        corr1 += d1 * hx_sum;
    }
    auto hsum = [](__m256 v, float corr) -> float {
        const __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        const __m128 s = _mm_add_ps(h, _mm_movehl_ps(h, h));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s))) - corr;
    };
    out0 = hsum(acc0, corr0);
    out1 = hsum(acc1, corr1);
}

template <int NT>
STRATA_Q2_AVX1_FN void rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out,
                            int r0, int r1) {
    if constexpr (NT == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            row_pair_nt1(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, a[0], nblocks,
                         out[0][r], out[0][r + 1]);
        }
        if (r < r1) row_multi<1>(w + (size_t) r * row_bytes, a, nblocks, &out[0][r]);
        return;
    }
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_multi<NT>(w + (size_t) r * row_bytes, a, nblocks, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int NT>
STRATA_Q2_AVX1_FN inline void row_bp_acc(const uint8_t* row, const ActQ* const* a, int npairs, __m128* acc) {
    for (int t = 0; t < NT; ++t) { acc[2 * t] = _mm_setzero_ps(); acc[2 * t + 1] = _mm_setzero_ps(); }
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones = _mm_set1_epi16(1);
    for (int p = 0; p < npairs; ++p) {
        const uint8_t* blk = row + (size_t) p * 36;
        for (int h = 0; h < 2; ++h) {
            uint16_t dh;
            std::memcpy(&dh, blk + h * 18, 2);
            const __m128 d = _mm_set1_ps(h2f_impl(dh));
            const __m128i c = _mm_loadu_si128((const __m128i*) (blk + 2 + h * 18));
            const __m128i c0 = _mm_and_si128(c, m3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(c, 2), m3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(c, 4), m3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi16(c, 6), m3);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q = a[t]->qp + (size_t) p * 128 + h * 16;
                __m128i s = _mm_maddubs_epi16(c0, _mm_load_si128((const __m128i*) q));
                s = _mm_add_epi16(s, _mm_maddubs_epi16(c1, _mm_load_si128((const __m128i*) (q + 32))));
                s = _mm_add_epi16(s, _mm_maddubs_epi16(c2, _mm_load_si128((const __m128i*) (q + 64))));
                s = _mm_add_epi16(s, _mm_maddubs_epi16(c3, _mm_load_si128((const __m128i*) (q + 96))));
                const __m128i i32 = _mm_sub_epi32(_mm_madd_epi16(s, ones),
                                                  _mm_load_si128((const __m128i*) (a[t]->psum + p * 8 + h * 4)));
                const __m128 v = _mm_mul_ps(_mm_cvtepi32_ps(i32),
                                            _mm_load_ps(a[t]->pscale + p * 8 + h * 4));
                __m128& x = acc[2 * t + h];
                x = _mm_add_ps(x, _mm_mul_ps(d, v));
            }
        }
    }
}

STRATA_Q2_AVX1_FN inline void row_bp_pair_nt1(const uint8_t* row0, const uint8_t* row1, const ActQ* a0, int npairs,
                                             float& out0, float& out1) {
    __m128 acc00 = _mm_setzero_ps(), acc01 = _mm_setzero_ps();
    __m128 acc10 = _mm_setzero_ps(), acc11 = _mm_setzero_ps();
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones = _mm_set1_epi16(1);
    for (int p = 0; p < npairs; ++p) {
        const uint8_t* blk0 = row0 + (size_t) p * 36;
        const uint8_t* blk1 = row1 + (size_t) p * 36;
        for (int h = 0; h < 2; ++h) {
            uint16_t dh0, dh1;
            std::memcpy(&dh0, blk0 + h * 18, 2);
            std::memcpy(&dh1, blk1 + h * 18, 2);
            const __m128 d0 = _mm_set1_ps(h2f_impl(dh0));
            const __m128 d1 = _mm_set1_ps(h2f_impl(dh1));
            const int8_t* q = a0->qp + (size_t) p * 128 + h * 16;
            const __m128i q0 = _mm_load_si128((const __m128i*) q);
            const __m128i q1 = _mm_load_si128((const __m128i*) (q + 32));
            const __m128i q2 = _mm_load_si128((const __m128i*) (q + 64));
            const __m128i q3 = _mm_load_si128((const __m128i*) (q + 96));
            const __m128i psum = _mm_load_si128((const __m128i*) (a0->psum + p * 8 + h * 4));
            const __m128 psc = _mm_load_ps(a0->pscale + p * 8 + h * 4);

            const __m128i c0 = _mm_loadu_si128((const __m128i*) (blk0 + 2 + h * 18));
            __m128i s0 = _mm_maddubs_epi16(_mm_and_si128(c0, m3), q0);
            s0 = _mm_add_epi16(s0, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c0, 2), m3), q1));
            s0 = _mm_add_epi16(s0, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c0, 4), m3), q2));
            s0 = _mm_add_epi16(s0, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c0, 6), m3), q3));
            const __m128 v0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(_mm_madd_epi16(s0, ones), psum)), psc);

            const __m128i c1 = _mm_loadu_si128((const __m128i*) (blk1 + 2 + h * 18));
            __m128i s1 = _mm_maddubs_epi16(_mm_and_si128(c1, m3), q0);
            s1 = _mm_add_epi16(s1, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c1, 2), m3), q1));
            s1 = _mm_add_epi16(s1, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c1, 4), m3), q2));
            s1 = _mm_add_epi16(s1, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(c1, 6), m3), q3));
            const __m128 v1 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(_mm_madd_epi16(s1, ones), psum)), psc);

            if (h == 0) {
                acc00 = _mm_add_ps(acc00, _mm_mul_ps(d0, v0));
                acc10 = _mm_add_ps(acc10, _mm_mul_ps(d1, v1));
            } else {
                acc01 = _mm_add_ps(acc01, _mm_mul_ps(d0, v0));
                acc11 = _mm_add_ps(acc11, _mm_mul_ps(d1, v1));
            }
        }
    }
    out0 = reduce1(acc00, acc01);
    out1 = reduce1(acc10, acc11);
}

template <int NT>
STRATA_Q2_AVX1_FN void rows_bp(const uint8_t* w, size_t row_bytes, int npairs, const ActQ* const* a, float* const* out,
                               int r0, int r1) {
    if constexpr (NT == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            row_bp_pair_nt1(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, a[0], npairs,
                            out[0][r], out[0][r + 1]);
        }
        if (r < r1) {
            __m128 acc[2];
            row_bp_acc<1>(w + (size_t) r * row_bytes, a, npairs, acc);
            out[0][r] = reduce1(acc[0], acc[1]);
        }
        return;
    }
    for (int r = r0; r < r1; ++r) {
        __m128 acc[2 * NT];
        row_bp_acc<NT>(w + (size_t) r * row_bytes, a, npairs, acc);
        for (int t = 0; t < NT; ++t) out[t][r] = reduce1(acc[2 * t], acc[2 * t + 1]);
    }
}

STRATA_Q2_AVX1_FN void rows_legacy_nt(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                                      float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows<1>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 2: rows<2>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 3: rows<3>(w, row_bytes, nblocks, a, out, r0, r1); break;
        case 4: rows<4>(w, row_bytes, nblocks, a, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                rows_legacy_nt(w, row_bytes, nblocks, a + t0, k, out + t0, r0, r1);
            }
    }
}

STRATA_Q2_AVX1_FN void rows_bp_nt(const uint8_t* w, size_t row_bytes, int npairs, const ActQ* const* a, int nt,
                                  float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_bp<1>(w, row_bytes, npairs, a, out, r0, r1); break;
        case 2: rows_bp<2>(w, row_bytes, npairs, a, out, r0, r1); break;
        case 3: rows_bp<3>(w, row_bytes, npairs, a, out, r0, r1); break;
        case 4: rows_bp<4>(w, row_bytes, npairs, a, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                rows_bp_nt(w, row_bytes, npairs, a + t0, k, out + t0, r0, r1);
            }
    }
}

#undef STRATA_USE_F16C
#undef STRATA_Q2_AVX1_FN
