// src/kernels/cpu/iq_avx1_rows.inl - row kernels of iq_avx1.cpp, included twice:
//   STRATA_USE_F16C 0 -> plain SSE4.2 + AVX1 (Sandy Bridge / STRATA_NO_F16C=1)
//   STRATA_USE_F16C 1 -> SSE4.2 + AVX1 + F16C (Ivy Bridge / Xeon E5 v2, behind cpu_f16c_ok())

STRATA_IQ1_FN inline float h2f_impl(uint16_t h) {
#if STRATA_USE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    return h2f_soft(h);
#endif
}

STRATA_IQ1_FN inline uint16_t f2h_impl(float f) {
#if STRATA_USE_F16C
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
#else
    return ggml_fp32_to_fp16(f);
#endif
}

// ---- 2-row unrolled NT=1 i-quant row dot (bit-identical per row to row_dot<TY, NT>) ----
template <int TY>
STRATA_IQ1_FN inline void row_dot_pair(const uint8_t* row_a, const uint8_t* row_b, int nblocks,
                                       const block_q8_K* y0, float& out_a, float& out_b) {
    const int pf = prefetch_distance();
    __m128 accf_a = _mm_setzero_ps();
    __m128 accf_b = _mm_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blka = row_a + (size_t) i * Fmt128<TY>::bytes;
        const uint8_t* blkb = row_b + (size_t) i * Fmt128<TY>::bytes;
        rows_ahead(blka, pf);
        rows_ahead(blkb, pf);
        __m128i accia0 = _mm_setzero_si128(), accia1 = _mm_setzero_si128();
        __m128i accib0 = _mm_setzero_si128(), accib1 = _mm_setzero_si128();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const int off = 64 * j + 32 * half;
                const uint8_t* q8 = (const uint8_t*) (y0[i].qs + off);
                const __m128i yv0 = _mm_loadu_si128((const __m128i*) q8);
                const __m128i yv1 = _mm_loadu_si128((const __m128i*) (q8 + 16));

                __m128i ga0, ga1, sa0, sa1, ca0, ca1;
                Fmt128<TY>::decode(blka, j, half, ga0, ga1, sa0, sa1, ca0, ca1);
                accia0 = madd_add(accia0, ga0, sa0, yv0, ca0);
                accia1 = madd_add(accia1, ga1, sa1, yv1, ca1);

                __m128i gb0, gb1, sb0, sb1, cb0, cb1;
                Fmt128<TY>::decode(blkb, j, half, gb0, gb1, sb0, sb1, cb0, cb1);
                accib0 = madd_add(accib0, gb0, sb0, yv0, cb0);
                accib1 = madd_add(accib1, gb1, sb1, yv1, cb1);
            }
        }
        const float dxa = h2f_impl(u16(blka)) * Fmt128<TY>::K;
        const float dxb = h2f_impl(u16(blkb)) * Fmt128<TY>::K;
        const float dy = y0[i].d;
        const __m128 fa = _mm_add_ps(_mm_cvtepi32_ps(accia0), _mm_cvtepi32_ps(accia1));
        const __m128 fb = _mm_add_ps(_mm_cvtepi32_ps(accib0), _mm_cvtepi32_ps(accib1));
        accf_a = _mm_add_ps(accf_a, _mm_mul_ps(_mm_set1_ps(dxa * dy), fa));
        accf_b = _mm_add_ps(accf_b, _mm_mul_ps(_mm_set1_ps(dxb * dy), fb));
    }
    out_a = hsum4(accf_a);
    out_b = hsum4(accf_b);
}

template <int TY, int NT>
STRATA_IQ1_FN inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    const int pf = prefetch_distance();
    __m128 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt128<TY>::bytes;
        rows_ahead(blk, pf);
        __m128i acci[NT][2];
        for (int t = 0; t < NT; ++t) acci[t][0] = acci[t][1] = _mm_setzero_si128();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m128i g0, g1, s0, s1, c0, c1;
                Fmt128<TY>::decode(blk, j, half, g0, g1, s0, s1, c0, c1);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const uint8_t* q8 = (const uint8_t*) (y[t][i].qs + off);
                    acci[t][0] = madd_add(acci[t][0], g0, s0, _mm_loadu_si128((const __m128i*) q8), c0);
                    acci[t][1] = madd_add(acci[t][1], g1, s1, _mm_loadu_si128((const __m128i*) (q8 + 16)), c1);
                }
            }
        }
        const float dx = h2f_impl(u16(blk)) * Fmt128<TY>::K;
        for (int t = 0; t < NT; ++t) {
            const __m128 f = _mm_add_ps(_mm_cvtepi32_ps(acci[t][0]), _mm_cvtepi32_ps(acci[t][1]));
            accf[t] = _mm_add_ps(accf[t], _mm_mul_ps(_mm_set1_ps(dx * y[t][i].d), f));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(accf[t]);
}

template <int TY, int NT>
STRATA_IQ1_FN inline void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                                  float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float gbuf[NT][8], ubuf[NT][8];
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        if constexpr (NT == 1) {
            for (int k = 0; k < 8; k += 2) {
                row_dot_pair<TY>(blob + (size_t) (r + k) * gu_row,
                                 blob + (size_t) (r + k + 1) * gu_row, nb, y[0], gbuf[0][k], gbuf[0][k + 1]);
                row_dot_pair<TY>(blob + up_off + (size_t) (r + k) * gu_row,
                                 blob + up_off + (size_t) (r + k + 1) * gu_row, nb, y[0], ubuf[0][k], ubuf[0][k + 1]);
            }
            swiglu_avx1(gbuf[0], ubuf[0], ff[0] + r, 8);
        } else {
            float gt[NT], ut[NT];
            for (int k = 0; k < 8; ++k) {
                row_dot<TY, NT>(blob + (size_t) (r + k) * gu_row, nb, y, gt);
                row_dot<TY, NT>(blob + up_off + (size_t) (r + k) * gu_row, nb, y, ut);
                for (int t = 0; t < NT; ++t) {
                    gbuf[t][k] = gt[t];
                    ubuf[t][k] = ut[t];
                }
            }
            for (int t = 0; t < NT; ++t) swiglu_avx1(gbuf[t], ubuf[t], ff[t] + r, 8);
        }
    }
    const int rem = r1 - r;
    if (rem > 0) {
        if constexpr (NT == 1) {
            int k = 0;
            for (; k + 1 < rem; k += 2) {
                row_dot_pair<TY>(blob + (size_t) (r + k) * gu_row,
                                 blob + (size_t) (r + k + 1) * gu_row, nb, y[0], gbuf[0][k], gbuf[0][k + 1]);
                row_dot_pair<TY>(blob + up_off + (size_t) (r + k) * gu_row,
                                 blob + up_off + (size_t) (r + k + 1) * gu_row, nb, y[0], ubuf[0][k], ubuf[0][k + 1]);
            }
            if (k < rem) {
                row_dot<TY, 1>(blob + (size_t) (r + k) * gu_row, nb, y, &gbuf[0][k]);
                row_dot<TY, 1>(blob + up_off + (size_t) (r + k) * gu_row, nb, y, &ubuf[0][k]);
            }
            swiglu_avx1(gbuf[0], ubuf[0], ff[0] + r, rem);
        } else {
            float gt[NT], ut[NT];
            for (int k = 0; k < rem; ++k) {
                row_dot<TY, NT>(blob + (size_t) (r + k) * gu_row, nb, y, gt);
                row_dot<TY, NT>(blob + up_off + (size_t) (r + k) * gu_row, nb, y, ut);
                for (int t = 0; t < NT; ++t) {
                    gbuf[t][k] = gt[t];
                    ubuf[t][k] = ut[t];
                }
            }
            for (int t = 0; t < NT; ++t) swiglu_avx1(gbuf[t], ubuf[t], ff[t] + r, rem);
        }
    }
}

template <int TY>
STRATA_IQ1_FN void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                              const void* const* act, float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

// ---- IQ4_NL (20) down rows against Q8_0 (hoisted dy_buf + 2-row unroll for NT==1) ----
template <int NT>
STRATA_IQ1_FN void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y,
                              float* const* out, int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    const int nb = n / QK4_NL;
    const int pf = prefetch_distance();
    float dy_buf[4][256];
    const bool use_dy = nb <= 256;
    if (use_dy) {
        for (int t = 0; t < NT; ++t)
            for (int ib = 0; ib < nb; ++ib) dy_buf[t][ib] = h2f_impl((uint16_t) y[t][ib].d);
    }
    int r = r0;
    if constexpr (NT == 1) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row_a = w + (size_t) r * row_bytes;
            const uint8_t* row_b = w + (size_t) (r + 1) * row_bytes;
            __m128 accf_a = _mm_setzero_ps();
            __m128 accf_b = _mm_setzero_ps();
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blka = row_a + (size_t) ib * sizeof(block_iq4_nl);
                const uint8_t* blkb = row_b + (size_t) ib * sizeof(block_iq4_nl);
                rows_ahead(blka, pf);
                rows_ahead(blkb, pf);
                const uint8_t* q8 = (const uint8_t*) y[0][ib].qs;
                const __m128i y0 = _mm_loadu_si128((const __m128i*) q8);
                const __m128i y1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                const float dy = use_dy ? dy_buf[0][ib] : h2f_impl((uint16_t) y[0][ib].d);

                const __m128i bitsa = _mm_loadu_si128((const __m128i*) (blka + 2));
                const __m128i va0 = _mm_shuffle_epi8(values, _mm_and_si128(bitsa, m4b));
                const __m128i va1 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bitsa, 4), m4b));
                const __m128i pa0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(va0, va0), _mm_sign_epi8(y0, va0)), ones);
                const __m128i pa1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(va1, va1), _mm_sign_epi8(y1, va1)), ones);
                const __m128 fa = _mm_add_ps(_mm_cvtepi32_ps(pa0), _mm_cvtepi32_ps(pa1));
                accf_a = _mm_add_ps(accf_a, _mm_mul_ps(_mm_set1_ps(h2f_impl(u16(blka)) * dy), fa));

                const __m128i bitsb = _mm_loadu_si128((const __m128i*) (blkb + 2));
                const __m128i vb0 = _mm_shuffle_epi8(values, _mm_and_si128(bitsb, m4b));
                const __m128i vb1 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bitsb, 4), m4b));
                const __m128i pb0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(vb0, vb0), _mm_sign_epi8(y0, vb0)), ones);
                const __m128i pb1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(vb1, vb1), _mm_sign_epi8(y1, vb1)), ones);
                const __m128 fb = _mm_add_ps(_mm_cvtepi32_ps(pb0), _mm_cvtepi32_ps(pb1));
                accf_b = _mm_add_ps(accf_b, _mm_mul_ps(_mm_set1_ps(h2f_impl(u16(blkb)) * dy), fb));
            }
            out[0][r] = hsum4(accf_a);
            out[0][r + 1] = hsum4(accf_b);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m128 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = row + (size_t) ib * sizeof(block_iq4_nl);
            rows_ahead(blk, pf);
            const __m128i bits = _mm_loadu_si128((const __m128i*) (blk + 2));
            const __m128i v0 = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4b));
            const __m128i v1 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4b));
            const __m128i aq0 = _mm_sign_epi8(v0, v0);
            const __m128i aq1 = _mm_sign_epi8(v1, v1);
            const float dx = h2f_impl(u16(blk));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* q8 = (const uint8_t*) y[t][ib].qs;
                const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(aq0, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) q8), v0)), ones);
                const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(aq1, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (q8 + 16)), v1)), ones);
                const __m128 f = _mm_add_ps(_mm_cvtepi32_ps(p0), _mm_cvtepi32_ps(p1));
                const float dy = use_dy ? dy_buf[t][ib] : h2f_impl((uint16_t) y[t][ib].d);
                accf[t] = _mm_add_ps(accf[t], _mm_mul_ps(_mm_set1_ps(dx * dy), f));
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum4(accf[t]);
    }
}

// ---- Q2_0 (42) down rows against Q8_0 (hoisted dy_buf + 2-row unroll for NT==1) ----
template <int NT>
STRATA_IQ1_FN void q2_0_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y,
                             float* const* out, int r0, int r1) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones = _mm_set1_epi16(1);
    const int nb = n / QK2_0;
    const int nb8 = n / QK8_0;
    const int pf = prefetch_distance();
    float dy_buf[4][256];
    const bool use_dy = nb8 <= 256;
    if (use_dy) {
        for (int t = 0; t < NT; ++t)
            for (int ib = 0; ib < nb8; ++ib) dy_buf[t][ib] = h2f_impl((uint16_t) y[t][ib].d);
    }
    int r = r0;
    if constexpr (NT == 1) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row_a = w + (size_t) r * row_bytes;
            const uint8_t* row_b = w + (size_t) (r + 1) * row_bytes;
            __m128 accf_a = _mm_setzero_ps();
            __m128 accf_b = _mm_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blka = row_a + (size_t) i * sizeof(block_q2_0);
                const uint8_t* blkb = row_b + (size_t) i * sizeof(block_q2_0);
                rows_ahead(blka, pf);
                rows_ahead(blkb, pf);
                const float dxa = h2f_impl(u16(blka));
                const float dxb = h2f_impl(u16(blkb));
                const uint8_t* qsa = blka + 2;
                const uint8_t* qsb = blkb + 2;
                for (int k = 0; k < 2; ++k) {
                    const uint8_t* q8 = (const uint8_t*) y[0][i * 2 + k].qs;
                    const __m128i y0 = _mm_loadu_si128((const __m128i*) q8);
                    const __m128i y1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i sub0 = _mm_maddubs_epi16(ones8, y0);
                    const __m128i sub1 = _mm_maddubs_epi16(ones8, y1);
                    const float dy = use_dy ? dy_buf[0][i * 2 + k] : h2f_impl((uint16_t) y[0][i * 2 + k].d);

                    const __m128i qa = _mm_cvtsi64_si128((long long) u64(qsa + 8 * k));
                    const __m128i ta01 = _mm_unpacklo_epi8(_mm_and_si128(qa, m3), _mm_and_si128(_mm_srli_epi16(qa, 2), m3));
                    const __m128i ta23 = _mm_unpacklo_epi8(_mm_and_si128(_mm_srli_epi16(qa, 4), m3), _mm_and_si128(_mm_srli_epi32(qa, 6), m3));
                    const __m128i da0 = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi16(ta01, ta23), y0), sub0);
                    const __m128i da1 = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi16(ta01, ta23), y1), sub1);
                    const __m128 fa = _mm_add_ps(_mm_cvtepi32_ps(_mm_madd_epi16(da0, ones)),
                                                 _mm_cvtepi32_ps(_mm_madd_epi16(da1, ones)));
                    accf_a = _mm_add_ps(accf_a, _mm_mul_ps(_mm_set1_ps(dxa * dy), fa));

                    const __m128i qb = _mm_cvtsi64_si128((long long) u64(qsb + 8 * k));
                    const __m128i tb01 = _mm_unpacklo_epi8(_mm_and_si128(qb, m3), _mm_and_si128(_mm_srli_epi16(qb, 2), m3));
                    const __m128i tb23 = _mm_unpacklo_epi8(_mm_and_si128(_mm_srli_epi16(qb, 4), m3), _mm_and_si128(_mm_srli_epi32(qb, 6), m3));
                    const __m128i db0 = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi16(tb01, tb23), y0), sub0);
                    const __m128i db1 = _mm_sub_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi16(tb01, tb23), y1), sub1);
                    const __m128 fb = _mm_add_ps(_mm_cvtepi32_ps(_mm_madd_epi16(db0, ones)),
                                                 _mm_cvtepi32_ps(_mm_madd_epi16(db1, ones)));
                    accf_b = _mm_add_ps(accf_b, _mm_mul_ps(_mm_set1_ps(dxb * dy), fb));
                }
            }
            out[0][r] = hsum4(accf_a);
            out[0][r + 1] = hsum4(accf_b);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m128 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_q2_0);
            rows_ahead(blk, pf);
            const float dx = h2f_impl(u16(blk));
            const uint8_t* qs = blk + 2;
            for (int k = 0; k < 2; ++k) {
                const __m128i q = _mm_cvtsi64_si128((long long) u64(qs + 8 * k));
                const __m128i c0 = _mm_and_si128(q, m3);
                const __m128i c1 = _mm_and_si128(_mm_srli_epi16(q, 2), m3);
                const __m128i c2 = _mm_and_si128(_mm_srli_epi16(q, 4), m3);
                const __m128i c3 = _mm_and_si128(_mm_srli_epi32(q, 6), m3);
                const __m128i t01 = _mm_unpacklo_epi8(c0, c1);
                const __m128i t23 = _mm_unpacklo_epi8(c2, c3);
                const __m128i k0 = _mm_unpacklo_epi16(t01, t23);
                const __m128i k1 = _mm_unpackhi_epi16(t01, t23);
                for (int t = 0; t < NT; ++t) {
                    const uint8_t* q8 = (const uint8_t*) y[t][i * 2 + k].qs;
                    const __m128i y0 = _mm_loadu_si128((const __m128i*) q8);
                    const __m128i y1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i d0 = _mm_sub_epi16(_mm_maddubs_epi16(k0, y0), _mm_maddubs_epi16(ones8, y0));
                    const __m128i d1 = _mm_sub_epi16(_mm_maddubs_epi16(k1, y1), _mm_maddubs_epi16(ones8, y1));
                    const __m128 f = _mm_add_ps(_mm_cvtepi32_ps(_mm_madd_epi16(d0, ones)),
                                                _mm_cvtepi32_ps(_mm_madd_epi16(d1, ones)));
                    const float dy = use_dy ? dy_buf[t][i * 2 + k] : h2f_impl((uint16_t) y[t][i * 2 + k].d);
                    accf[t] = _mm_add_ps(accf[t], _mm_mul_ps(_mm_set1_ps(dx * dy), f));
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum4(accf[t]);
    }
}

// ---- Q8_0 (8) down rows against Q8_0 (hoisted dy_buf + 2-row unroll for NT==1) ----
template <int NT>
STRATA_IQ1_FN void q8_0_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y,
                             float* const* out, int r0, int r1) {
    const __m128i ones = _mm_set1_epi16(1);
    const int nb = n / QK8_0;
    const int pf = prefetch_distance();
    float dy_buf[4][256];
    const bool use_dy = nb <= 256;
    if (use_dy) {
        for (int t = 0; t < NT; ++t)
            for (int ib = 0; ib < nb; ++ib) dy_buf[t][ib] = h2f_impl((uint16_t) y[t][ib].d);
    }
    int r = r0;
    if constexpr (NT == 1) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row_a = w + (size_t) r * row_bytes;
            const uint8_t* row_b = w + (size_t) (r + 1) * row_bytes;
            __m128 accf_a = _mm_setzero_ps();
            __m128 accf_b = _mm_setzero_ps();
            for (int ib = 0; ib < nb; ++ib) {
                const uint8_t* blka = row_a + (size_t) ib * sizeof(block_q8_0);
                const uint8_t* blkb = row_b + (size_t) ib * sizeof(block_q8_0);
                rows_ahead(blka, pf);
                rows_ahead(blkb, pf);
                const uint8_t* q8 = (const uint8_t*) y[0][ib].qs;
                const __m128i y0 = _mm_loadu_si128((const __m128i*) q8);
                const __m128i y1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                const float dy = use_dy ? dy_buf[0][ib] : h2f_impl((uint16_t) y[0][ib].d);

                const __m128i qa0 = _mm_loadu_si128((const __m128i*) (blka + 2));
                const __m128i qa1 = _mm_loadu_si128((const __m128i*) (blka + 18));
                const __m128i pa0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(qa0), _mm_sign_epi8(y0, qa0)), ones);
                const __m128i pa1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(qa1), _mm_sign_epi8(y1, qa1)), ones);
                const __m128 fa = _mm_add_ps(_mm_cvtepi32_ps(pa0), _mm_cvtepi32_ps(pa1));
                accf_a = _mm_add_ps(accf_a, _mm_mul_ps(_mm_set1_ps(h2f_impl(u16(blka)) * dy), fa));

                const __m128i qb0 = _mm_loadu_si128((const __m128i*) (blkb + 2));
                const __m128i qb1 = _mm_loadu_si128((const __m128i*) (blkb + 18));
                const __m128i pb0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(qb0), _mm_sign_epi8(y0, qb0)), ones);
                const __m128i pb1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(qb1), _mm_sign_epi8(y1, qb1)), ones);
                const __m128 fb = _mm_add_ps(_mm_cvtepi32_ps(pb0), _mm_cvtepi32_ps(pb1));
                accf_b = _mm_add_ps(accf_b, _mm_mul_ps(_mm_set1_ps(h2f_impl(u16(blkb)) * dy), fb));
            }
            out[0][r] = hsum4(accf_a);
            out[0][r + 1] = hsum4(accf_b);
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m128 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = row + (size_t) ib * sizeof(block_q8_0);
            rows_ahead(blk, pf);
            const __m128i q0 = _mm_loadu_si128((const __m128i*) (blk + 2));
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (blk + 18));
            const __m128i a0 = _mm_abs_epi8(q0);
            const __m128i a1 = _mm_abs_epi8(q1);
            const float dx = h2f_impl(u16(blk));
            for (int t = 0; t < NT; ++t) {
                const uint8_t* q8 = (const uint8_t*) y[t][ib].qs;
                const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) q8), q0)), ones);
                const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (q8 + 16)), q1)), ones);
                const __m128 f = _mm_add_ps(_mm_cvtepi32_ps(p0), _mm_cvtepi32_ps(p1));
                const float dy = use_dy ? dy_buf[t][ib] : h2f_impl((uint16_t) y[t][ib].d);
                accf[t] = _mm_add_ps(accf[t], _mm_mul_ps(_mm_set1_ps(dx * dy), f));
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum4(accf[t]);
    }
}

STRATA_IQ1_FN void gu_dispatch(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                               const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

STRATA_IQ1_FN void down_dispatch(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                                 float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt && t < 8; ++t) y[t] = (const block_q8_0*) hq[t];
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        if (type == 20) {
            switch (k) {
                case 1: iq4nl_rows<1>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 2: iq4nl_rows<2>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 3: iq4nl_rows<3>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                default: iq4nl_rows<4>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
            }
        } else if (type == 42) {
            switch (k) {
                case 1: q2_0_rows<1>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 2: q2_0_rows<2>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 3: q2_0_rows<3>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                default: q2_0_rows<4>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
            }
        } else if (type == 8) {
            switch (k) {
                case 1: q8_0_rows<1>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 2: q8_0_rows<2>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                case 3: q8_0_rows<3>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
                default: q8_0_rows<4>(w, row_bytes, n, y + t0, out + t0, r0, r1); break;
            }
        }
    }
}

STRATA_IQ1_FN inline void quantize_block_q8_0_vecs(const __m256 v0, const __m256 v1,
                                                   const __m256 v2, const __m256 v3,
                                                   block_q8_0* out) {
    const __m256 signBit = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
    __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
    max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
    const float d = _mm_cvtss_f32(max4) / 127.f;
    out->d = f2h_impl(d);
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    const __m256 mul = _mm256_set1_ps(id);
    const __m256i i0 = round_away_zero_epi32(_mm256_mul_ps(v0, mul), signBit, half, one);
    const __m256i i1 = round_away_zero_epi32(_mm256_mul_ps(v1, mul), signBit, half, one);
    const __m256i i2 = round_away_zero_epi32(_mm256_mul_ps(v2, mul), signBit, half, one);
    const __m256i i3 = round_away_zero_epi32(_mm256_mul_ps(v3, mul), signBit, half, one);
    const __m128i ni0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extractf128_si256(i0, 1));
    const __m128i ni1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extractf128_si256(i1, 1));
    const __m128i ni2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extractf128_si256(i2, 1));
    const __m128i ni3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extractf128_si256(i3, 1));
    _mm_storeu_si128((__m128i*) (out->qs + 0), _mm_packs_epi16(ni0, ni1));
    _mm_storeu_si128((__m128i*) (out->qs + 16), _mm_packs_epi16(ni2, ni3));
}

STRATA_IQ1_FN void q8_0_quant_impl(const float* x, void* vy, int64_t k) {
    block_q8_0* y = (block_q8_0*) vy;
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; ++i, x += QK8_0) {
        const __m256 v0 = _mm256_loadu_ps(x + 0);
        const __m256 v1 = _mm256_loadu_ps(x + 8);
        const __m256 v2 = _mm256_loadu_ps(x + 16);
        const __m256 v3 = _mm256_loadu_ps(x + 24);
        quantize_block_q8_0_vecs(v0, v1, v2, v3, &y[i]);
    }
}

STRATA_IQ1_FN int q8_0_quant_bf16_checked_impl(const uint16_t* x, void* vy, int64_t k) {
    block_q8_0* y = (block_q8_0*) vy;
    const int64_t nb = k / QK8_0;
    const __m128i inf_mask = _mm_set1_epi16(0x7F80);
    const __m256 signBit = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int64_t i = 0; i < nb; ++i) {
        const uint16_t* xb = x + i * QK8_0;
        const __m128i r0 = _mm_loadu_si128((const __m128i*) (xb + 0));
        const __m128i r1 = _mm_loadu_si128((const __m128i*) (xb + 8));
        const __m128i r2 = _mm_loadu_si128((const __m128i*) (xb + 16));
        const __m128i r3 = _mm_loadu_si128((const __m128i*) (xb + 24));
        const __m128i b0 = _mm_cmpeq_epi16(_mm_and_si128(r0, inf_mask), inf_mask);
        const __m128i b1 = _mm_cmpeq_epi16(_mm_and_si128(r1, inf_mask), inf_mask);
        const __m128i b2 = _mm_cmpeq_epi16(_mm_and_si128(r2, inf_mask), inf_mask);
        const __m128i b3 = _mm_cmpeq_epi16(_mm_and_si128(r3, inf_mask), inf_mask);
        const __m128i bad = _mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3));
        if (!_mm_testz_si128(bad, bad)) return 1;

        const __m256 v0 = bf16x8_to_fp32(r0);
        const __m256 v1 = bf16x8_to_fp32(r1);
        const __m256 v2 = bf16x8_to_fp32(r2);
        const __m256 v3 = bf16x8_to_fp32(r3);
        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float maxScalar = _mm_cvtss_f32(max4);
        const float d = maxScalar / 127.0f;
        if (maxScalar > 0.0f) {
            if (!std::isfinite(127.0f / maxScalar) || d == 0.0f || !std::isfinite(1.0f / d) || d > 65504.0f) {
                return 2;
            }
        }
        y[i].d = f2h_impl(d);
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);
        const __m256i i0 = round_away_zero_epi32(_mm256_mul_ps(v0, mul), signBit, half, one);
        const __m256i i1 = round_away_zero_epi32(_mm256_mul_ps(v1, mul), signBit, half, one);
        const __m256i i2 = round_away_zero_epi32(_mm256_mul_ps(v2, mul), signBit, half, one);
        const __m256i i3 = round_away_zero_epi32(_mm256_mul_ps(v3, mul), signBit, half, one);
        const __m128i ni0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extractf128_si256(i0, 1));
        const __m128i ni1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extractf128_si256(i1, 1));
        const __m128i ni2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extractf128_si256(i2, 1));
        const __m128i ni3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extractf128_si256(i3, 1));
        _mm_storeu_si128((__m128i*) (y[i].qs + 0), _mm_packs_epi16(ni0, ni1));
        _mm_storeu_si128((__m128i*) (y[i].qs + 16), _mm_packs_epi16(ni2, ni3));
    }
    return 0;
}

#undef STRATA_USE_F16C
#undef STRATA_IQ1_FN
