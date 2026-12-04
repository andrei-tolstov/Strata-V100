// src/kernels/cpu/kq_avx1_rows.inl - AVX1 multi-token K-quant / Q5_1 / Q8_0 row kernels, included twice:
//   STRATA_USE_F16C 0 -> software h2f (Sandy Bridge / STRATA_NO_F16C=1)
//   STRATA_USE_F16C 1 -> hardware F16C _mm_cvtph_ps (Ivy Bridge / Xeon E5 v2, behind cpu_f16c_ok())
//
// Integer SIMD stays 128-bit (SSE4.2 / SSSE3 / SSE2); float ops avoid FMA so pre-Haswell CPUs run cleanly.

STRATA_KQ_AVX1_FN inline float h2f_impl(uint16_t h) {
#if STRATA_USE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    return h2f_soft(h);
#endif
}

STRATA_KQ_AVX1_FN inline float half_at(const void* block, int idx) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*) block + 2 * idx, 2);
    return h2f_impl(h);
}

STRATA_KQ_AVX1_FN inline float hsum4(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

STRATA_KQ_AVX1_FN inline int hsum_i32_4(__m128i v) {
    __m128i hi = _mm_shuffle_epi32(v, 0x4E);
    v = _mm_add_epi32(v, hi);
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

// Expand 16 bits (in low 16 bits of mask16) into 16 byte lanes: 0xFF where bit is set, 0x00 otherwise.
STRATA_KQ_AVX1_FN inline __m128i bytes_from_bits_16(uint32_t mask16) {
    const __m128i shuf_mask = _mm_set_epi64x(0x0101010101010101ull, 0x0000000000000000ull);
    const __m128i bit_mask = _mm_set1_epi64x(0x7fbfdfeff7fbfdfeull);
    __m128i bytes = _mm_shuffle_epi8(_mm_set1_epi32((int) mask16), shuf_mask);
    bytes = _mm_or_si128(bytes, bit_mask);
    return _mm_cmpeq_epi8(bytes, _mm_set1_epi64x(-1));
}

template <int NT>
STRATA_KQ_AVX1_FN inline void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m128 acc[NT], acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0);
        const float xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        uint8_t sc_bytes[8];
        std::memcpy(sc_bytes, utmp, 8);
        const __m128i mins8 = _mm_setr_epi32((int) utmp[2], (int) utmp[3], 0, 0);
        const __m128i mins16 = _mm_cvtepu8_epi16(mins8);

        __m128i q4l0[4], q4l1[4], q4h0[4], q4h1[4];
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < 4; ++j) {
            const __m128i b0 = _mm_loadu_si128((const __m128i*) q4);
            const __m128i b1 = _mm_loadu_si128((const __m128i*) (q4 + 16));
            q4 += 32;
            q4l0[j] = _mm_and_si128(b0, m4);
            q4l1[j] = _mm_and_si128(b1, m4);
            q4h0[j] = _mm_and_si128(_mm_srli_epi16(b0, 4), m4);
            q4h1[j] = _mm_and_si128(_mm_srli_epi16(b1, 4), m4);
        }

        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m128i q8s0 = _mm_loadu_si128((const __m128i*) y->bsums);
            const __m128i q8s1 = _mm_loadu_si128((const __m128i*) (y->bsums + 8));
            const __m128i q8s = _mm_hadd_epi16(q8s0, q8s1);
            const __m128i prod = _mm_madd_epi16(mins16, q8s);
            acc_m[t] = _mm_add_ps(acc_m[t], _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)));

            const int8_t* q8 = y->qs;
            __m128i sumi = _mm_setzero_si128();
            for (int j = 0; j < 4; ++j) {
                const __m128i vsc_l = _mm_set1_epi16((int16_t) sc_bytes[2 * j + 0]);
                const __m128i vsc_h = _mm_set1_epi16((int16_t) sc_bytes[2 * j + 1]);
                const __m128i p0l = _mm_maddubs_epi16(q4l0[j], _mm_loadu_si128((const __m128i*) q8));
                const __m128i p1l = _mm_maddubs_epi16(q4l1[j], _mm_loadu_si128((const __m128i*) (q8 + 16)));
                q8 += 32;
                const __m128i p0h = _mm_maddubs_epi16(q4h0[j], _mm_loadu_si128((const __m128i*) q8));
                const __m128i p1h = _mm_maddubs_epi16(q4h1[j], _mm_loadu_si128((const __m128i*) (q8 + 16)));
                q8 += 32;
                const __m128i s32l = _mm_add_epi32(_mm_madd_epi16(p0l, vsc_l), _mm_madd_epi16(p1l, vsc_l));
                const __m128i s32h = _mm_add_epi32(_mm_madd_epi16(p0h, vsc_h), _mm_madd_epi16(p1h, vsc_h));
                sumi = _mm_add_epi32(sumi, _mm_add_epi32(s32l, s32h));
            }
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(sumi)));
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[t] = hsum4(acc[t]) + hsum4(acc_m[t]);
    }
}

template <int NT>
STRATA_KQ_AVX1_FN inline void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    for (int i = 0; i < nb; ++i) {
        const float xd = h2f_impl(u16((const uint8_t*) &x[i] + 208));
        const int8_t* sc = x[i].scales;
        const __m128i sc_lo = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*) sc));
        const __m128i sc_hi = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));

        // Unpack all 256 unsigned 6-bit elements (values 0..63) once across tokens.
        // Group layout matches block_q6_K: 2 halves of 128; within each half, 4 strides x 2 is-groups (16 bytes each).
        __m128i qw[16];
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = x[i].ql + 64 * n;
            const uint8_t* qh = x[i].qh + 32 * n;
            for (int is = 0; is < 2; ++is) {
                const int l0 = 16 * is;
                const __m128i qla = _mm_loadu_si128((const __m128i*) (ql + l0));
                const __m128i qlb = _mm_loadu_si128((const __m128i*) (ql + l0 + 32));
                const __m128i qhv = _mm_loadu_si128((const __m128i*) (qh + l0));
                const int base = 8 * n + is;
                qw[base + 0] = _mm_or_si128(_mm_and_si128(qla, m0f),
                                            _mm_slli_epi16(_mm_and_si128(qhv, m03), 4));
                qw[base + 2] = _mm_or_si128(_mm_and_si128(qlb, m0f),
                                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4));
                qw[base + 4] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qla, 4), m0f),
                                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4));
                qw[base + 6] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlb, 4), m0f),
                                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m128i bs_lo = _mm_loadu_si128((const __m128i*) y->bsums);
            const __m128i bs_hi = _mm_loadu_si128((const __m128i*) (y->bsums + 8));
            const __m128i min_sum_v = _mm_add_epi32(_mm_madd_epi16(sc_lo, bs_lo), _mm_madd_epi16(sc_hi, bs_hi));
            __m128i sumi = _mm_setzero_si128();
            for (int k = 0; k < 16; ++k) {
                const __m128i p = _mm_maddubs_epi16(qw[k], _mm_loadu_si128((const __m128i*) (y->qs + 16 * k)));
                sumi = _mm_add_epi32(sumi, _mm_madd_epi16(p, _mm_set1_epi16((int16_t) sc[k])));
            }
            const int total_i = hsum_i32_4(sumi) - (hsum_i32_4(min_sum_v) << 5);
            acc[t] += (xd * y->d) * (float) total_i;
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = acc[t];
}

template <int NT>
STRATA_KQ_AVX1_FN inline void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i b16 = _mm_set1_epi8(0x10);
    const __m128i ones = _mm_set1_epi16(1);
    __m128 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm_setzero_ps();
        summs[t] = 0.f;
    }
    for (int ib = 0; ib < nb; ++ib) {
        const float dx = half_at(&x[ib], 0);
        const float xm = half_at(&x[ib], 1);
        const uint32_t qh = u32(x[ib].qh);
        const __m128i qs = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m128i qx0 = _mm_or_si128(_mm_and_si128(qs, m4), _mm_and_si128(bytes_from_bits_16(qh & 0xFFFFu), b16));
        const __m128i qx1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qs, 4), m4),
                                         _mm_and_si128(bytes_from_bits_16(qh >> 16), b16));
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const float dy = half_at(y, 0);
            const __m128i p0 = _mm_maddubs_epi16(qx0, _mm_loadu_si128((const __m128i*) y->qs));
            const __m128i p1 = _mm_maddubs_epi16(qx1, _mm_loadu_si128((const __m128i*) (y->qs + 16)));
            // Max |p0|, |p1| <= 31 * 127 * 2 = 7874, so p0 + p1 fits in int16 (<= 15748 < 32767).
            const __m128i s32 = _mm_madd_epi16(_mm_add_epi16(p0, p1), ones);
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_cvtepi32_ps(s32), _mm_set1_ps(dx * dy)));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]) + summs[t];
}

template <int NT>
STRATA_KQ_AVX1_FN inline void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = half_at(&x[ib], 0);
        const __m128i qx0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m128i qx1 = _mm_loadu_si128((const __m128i*) (x[ib].qs + 16));
        const __m128i ax0 = _mm_sign_epi8(qx0, qx0);
        const __m128i ax1 = _mm_sign_epi8(qx1, qx1);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const float yd = half_at(y, 0);
            const __m128i sy0 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*) y->qs), qx0);
            const __m128i sy1 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (y->qs + 16)), qx1);
            const __m128i p0 = _mm_maddubs_epi16(ax0, sy0);
            const __m128i p1 = _mm_maddubs_epi16(ax1, sy1);
            const __m128i s32 = _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_set1_ps(xd * yd), _mm_cvtepi32_ps(s32)));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]);
}

template <int NT>
STRATA_KQ_AVX1_FN inline void dot_rows(int type, const uint8_t* row, int n, const void* const* act, float* res) {
    switch (type) {
        case 12: q4k_dot<NT>((const block_q4_K*) row, n / QK_K, act, res); break;
        case 14: q6k_dot<NT>((const block_q6_K*) row, n / QK_K, act, res); break;
        case 7:  q5_1_dot<NT>((const block_q5_1*) row, n / QK5_1, act, res); break;
        case 8:  q8_0_dot<NT>((const block_q8_0*) row, n / QK8_0, act, res); break;
        default: break;
    }
}

STRATA_KQ_AVX1_FN void gu_rows_nt(int gu_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                  const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        float g[4], u[4];
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            switch (k) {
                case 1:
                    dot_rows<1>(gu_type, gr, n, act + t0, g);
                    dot_rows<1>(gu_type, ur, n, act + t0, u);
                    break;
                case 2:
                    dot_rows<2>(gu_type, gr, n, act + t0, g);
                    dot_rows<2>(gu_type, ur, n, act + t0, u);
                    break;
                case 3:
                    dot_rows<3>(gu_type, gr, n, act + t0, g);
                    dot_rows<3>(gu_type, ur, n, act + t0, u);
                    break;
                default:
                    dot_rows<4>(gu_type, gr, n, act + t0, g);
                    dot_rows<4>(gu_type, ur, n, act + t0, u);
                    break;
            }
            for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

STRATA_KQ_AVX1_FN void rows_nt(int d_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                               float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        float s[4];
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * row_bytes;
            switch (k) {
                case 1: dot_rows<1>(d_type, wr, n, act + t0, s); break;
                case 2: dot_rows<2>(d_type, wr, n, act + t0, s); break;
                case 3: dot_rows<3>(d_type, wr, n, act + t0, s); break;
                default: dot_rows<4>(d_type, wr, n, act + t0, s); break;
            }
            for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
        }
    }
}

#undef STRATA_USE_F16C
#undef STRATA_KQ_AVX1_FN
