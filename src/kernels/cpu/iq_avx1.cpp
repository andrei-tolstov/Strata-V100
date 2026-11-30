// src/kernels/cpu/iq_avx1.cpp - the i-quant expert rows, vectorized SwiGLU and Q8_0/Q8_K quantizers for CPUs
// without AVX2 (STRATA_ISA_FLOOR=avx or portable dual-ISA dispatch: Sandy/Ivy Bridge, Xeon E5 v1/v2).
//
// See iq_avx1.hpp and iq_avx1_rows.inl.
// This file is compiled for SSE4.2 + AVX with AVX2/FMA/F16C explicitly off (CMakeLists.txt), and the engine
// calls it only behind cpu_avx1_ok().  Hardware F16C helpers live in namespace f16c under target("f16c") and
// run only when cpu_f16c_ok() (Ivy Bridge / Xeon E5 v2); Sandy Bridge and STRATA_NO_F16C=1 take namespace plain.
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(__AVX__)
#error "iq_avx1.cpp must be compiled with AVX enabled (see the per-source flags in CMakeLists.txt)"
#endif
#if defined(__FMA__) || defined(__F16C__)
#error "iq_avx1.cpp must be compiled without FMA/F16C: it runs on CPUs (Sandy/Ivy Bridge) that lack them"
#endif

namespace strata::kernels::cpu {
namespace {

// fp16 -> fp32 without F16C (expert.cpp's h2f: the conversion written out, subnormals included).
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

inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// The sign-vector pattern of iq_avx2.cpp's sgn_vec_at in 128-bit: 16 values from two sign bytes.
inline __m128i sgn16(uint32_t w, int byte_pair) {   // byte_pair 0: bytes 0-1 (values 0-15), 1: bytes 2-3
    const __m128i bits = _mm_shuffle_epi8(_mm_set1_epi32((int) w),
                                          byte_pair ? _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)
                                                    : _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m128i sel = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    return _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(bits, sel), sel), _mm_set1_epi8(1));
}

// keven_signs_q2xs as a constexpr table (byte k = 0xFF when bit k of ksigns_iq2xs[i] is set, 0x01 otherwise).
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);          // == ksigns_iq2xs[i]
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

inline float hsum4(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector and
// scales as TWO 16-value halves (g0/g1, s0/s1, c0/c1).
template <int TY> struct Fmt128;

template <> struct Fmt128<16> {   // IQ2_XXS: d, qs[32] u16 (66 bytes)
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g0 = _mm_set_epi64x((long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        g1 = _mm_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255]);
        s0 = _mm_set_epi64x((long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
        s1 = _mm_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127]);
        c0 = c1 = _mm_set1_epi16((short) (2 * (int) (w1 >> 28) + 1));
    }
};

template <> struct Fmt128<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid + 7-bit sign), scales[8] (74 bytes)
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const uint8_t* qp = b + 2 + 16 * j + 8 * half;
        const uint16_t v0 = u16(qp), v1 = u16(qp + 2), v2 = u16(qp + 4), v3 = u16(qp + 6);
        g0 = _mm_set_epi64x((long long) iq2xs_grid[v1 & 511], (long long) iq2xs_grid[v0 & 511]);
        g1 = _mm_set_epi64x((long long) iq2xs_grid[v3 & 511], (long long) iq2xs_grid[v2 & 511]);
        s0 = _mm_set_epi64x((long long) even_signs.v[v1 >> 9], (long long) even_signs.v[v0 >> 9]);
        s1 = _mm_set_epi64x((long long) even_signs.v[v3 >> 9], (long long) even_signs.v[v2 >> 9]);
        const uint8_t sb = b[66 + 2 * j + half];
        c0 = _mm_set1_epi16((short) (2 * (sb & 15) + 1));
        c1 = _mm_set1_epi16((short) (2 * (sb >> 4) + 1));
    }
};

template <> struct Fmt128<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g0 = _mm_set_epi32((int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]],
                           (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        g1 = _mm_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]],
                           (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        s0 = _mm_set_epi64x((long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        s1 = _mm_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127]);
        c0 = c1 = _mm_set1_epi16((short) (2 * (int) (w >> 28) + 1));
    }
};

template <> struct Fmt128<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4] (direct bit-shift grid indexing)
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const unsigned h = b[66 + 2 * j + half];
        g0 = _mm_set_epi32((int) iq3s_grid[q[3] | ((h << 5) & 256U)],
                           (int) iq3s_grid[q[2] | ((h << 6) & 256U)],
                           (int) iq3s_grid[q[1] | ((h << 7) & 256U)],
                           (int) iq3s_grid[q[0] | ((h << 8) & 256U)]);
        g1 = _mm_set_epi32((int) iq3s_grid[q[7] | ((h << 1) & 256U)],
                           (int) iq3s_grid[q[6] | ((h << 2) & 256U)],
                           (int) iq3s_grid[q[5] | ((h << 3) & 256U)],
                           (int) iq3s_grid[q[4] | ((h << 4) & 256U)]);
        const uint32_t sg = u32(b + 74 + 8 * j + 4 * half);
        s0 = sgn16(sg, 0);
        s1 = sgn16(sg, 1);
        const uint8_t s = b[106 + j];
        c0 = c1 = _mm_set1_epi16((short) (2 * (int) (half ? s >> 4 : s & 15) + 1));
    }
};

template <> struct Fmt128<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8] (direct bit-shift)
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const uint8_t* q = b + 2 + 8 * j + 4 * half;
        const unsigned h = b[66 + 2 * j + half];
        g0 = _mm_set_epi64x((long long) iq2s_grid[q[1] | ((h << 6) & 0x300U)],
                            (long long) iq2s_grid[q[0] | ((h << 8) & 0x300U)]);
        g1 = _mm_set_epi64x((long long) iq2s_grid[q[3] | ((h << 2) & 0x300U)],
                            (long long) iq2s_grid[q[2] | ((h << 4) & 0x300U)]);
        const uint32_t sg = u32(b + 2 + 32 + 8 * j + 4 * half);
        s0 = sgn16(sg, 0);
        s1 = sgn16(sg, 1);
        const uint8_t sb = b[74 + 2 * j + half];
        c0 = _mm_set1_epi16((short) (2 * (sb & 15) + 1));
        c1 = _mm_set1_epi16((short) (2 * (sb >> 4) + 1));
    }
};

template <> struct Fmt128<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m128i& g0, __m128i& g1, __m128i& s0, __m128i& s1, __m128i& c0, __m128i& c1) {
        const int H = 2 * j + half;
        const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*) (b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m128i v0 = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4));
        const __m128i v1 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
        g0 = _mm_sign_epi8(v0, v0);
        g1 = _mm_sign_epi8(v1, v1);
        s0 = _mm_sign_epi8(_mm_set1_epi8(1), v0);
        s1 = _mm_sign_epi8(_mm_set1_epi8(1), v1);
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        c0 = c1 = _mm_set1_epi16((short) (ls - 32));
    }
};

inline __m128i madd_add(__m128i acc, __m128i g, __m128i sgn, __m128i yv, __m128i sc) {
    return _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(g, _mm_sign_epi8(yv, sgn)), sc));
}

inline __m256 bf16x8_to_fp32(__m128i v) {
    const __m128i z = _mm_setzero_si128();
    const __m128 lo = _mm_castsi128_ps(_mm_unpacklo_epi16(z, v));
    const __m128 hi = _mm_castsi128_ps(_mm_unpackhi_epi16(z, v));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

inline __m256i round_away_zero_epi32(__m256 q, __m256 signBit, __m256 half, __m256 one) {
    const __m256 abs_q = _mm256_andnot_ps(signBit, q);
    const __m256 abs_t = _mm256_round_ps(abs_q, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 ge = _mm256_cmp_ps(_mm256_sub_ps(abs_q, abs_t), half, _CMP_GE_OQ);
    const __m256 rounded = _mm256_or_ps(_mm256_add_ps(abs_t, _mm256_and_ps(ge, one)), _mm256_and_ps(q, signBit));
    return _mm256_cvttps_epi32(rounded);
}

namespace plain {
#define STRATA_USE_F16C 0
#define STRATA_IQ1_FN
#include "iq_avx1_rows.inl"
}  // namespace plain

namespace f16c {
#define STRATA_USE_F16C 1
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_IQ1_FN __attribute__((target("f16c")))
#else
#define STRATA_IQ1_FN
#endif
#include "iq_avx1_rows.inl"
}  // namespace f16c

}  // namespace

void swiglu_avx1(const float* g, const float* u, float* out, int n) {
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 sign_neg = _mm256_set1_ps(-0.0F);
    const __m256 log2e = _mm256_set1_ps(1.44269504F);
    const __m256 ln2_hi = _mm256_set1_ps(-0.693145751953125F);
    const __m256 ln2_lo = _mm256_set1_ps(-1.42860677e-6F);
    const __m256 c5 = _mm256_set1_ps(1.9875691500e-4F);
    const __m256 c4 = _mm256_set1_ps(1.3981999507e-3F);
    const __m256 c3 = _mm256_set1_ps(8.3334519073e-3F);
    const __m256 c2 = _mm256_set1_ps(4.1665795894e-2F);
    const __m256 c1 = _mm256_set1_ps(1.6666665459e-1F);
    const __m256 c0 = _mm256_set1_ps(5.0000001201e-1F);
    const __m128i lo_126 = _mm_set1_epi32(-126);
    const __m128i hi_127 = _mm_set1_epi32(127);
    const __m256 two = _mm256_set1_ps(2.0F);
    const __m256 lo_lim = _mm256_set1_ps(-87.3365479F);
    const __m256 hi_lim = _mm256_set1_ps(88.7228394F);
    const __m256 pos_inf = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));

    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(g + i);
        const __m256 v = _mm256_xor_ps(x, sign_neg);
        const __m256 k_f = _mm256_round_ps(_mm256_mul_ps(v, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_add_ps(_mm256_mul_ps(k_f, ln2_hi), v);
        r = _mm256_add_ps(_mm256_mul_ps(k_f, ln2_lo), r);
        __m256 p = _mm256_add_ps(_mm256_mul_ps(c5, r), c4);
        p = _mm256_add_ps(_mm256_mul_ps(p, r), c3);
        p = _mm256_add_ps(_mm256_mul_ps(p, r), c2);
        p = _mm256_add_ps(_mm256_mul_ps(p, r), c1);
        p = _mm256_add_ps(_mm256_mul_ps(p, r), c0);
        p = _mm256_add_ps(_mm256_mul_ps(p, _mm256_mul_ps(r, r)), r);
        p = _mm256_add_ps(p, one);
        const __m256i k = _mm256_cvttps_epi32(k_f);
        const __m128i k_lo = _mm256_castsi256_si128(k);
        const __m128i k_hi = _mm256_extractf128_si256(k, 1);
        const __m128i c_lo = _mm_min_epi32(_mm_max_epi32(k_lo, lo_126), hi_127);
        const __m128i c_hi = _mm_min_epi32(_mm_max_epi32(k_hi, lo_126), hi_127);
        const __m128 p_lo = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(c_lo, hi_127), 23));
        const __m128 p_hi = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(c_hi, hi_127), 23));
        const __m256 power = _mm256_insertf128_ps(_mm256_castps128_ps256(p_lo), p_hi, 1);
        const __m128 b_lo = _mm_castsi128_ps(_mm_cmpgt_epi32(k_lo, hi_127));
        const __m128 b_hi = _mm_castsi128_ps(_mm_cmpgt_epi32(k_hi, hi_127));
        const __m256 beyond = _mm256_insertf128_ps(_mm256_castps128_ps256(b_lo), b_hi, 1);
        __m256 e = _mm256_mul_ps(_mm256_mul_ps(p, power), _mm256_blendv_ps(one, two, beyond));
        e = _mm256_blendv_ps(e, _mm256_setzero_ps(), _mm256_cmp_ps(v, lo_lim, _CMP_LT_OQ));
        e = _mm256_blendv_ps(e, pos_inf, _mm256_cmp_ps(v, hi_lim, _CMP_GE_OQ));
        e = _mm256_blendv_ps(e, v, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        const __m256 silu = _mm256_div_ps(x, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(silu, _mm256_loadu_ps(u + i)));
    }
    for (; i < n; ++i) out[i] = (g[i] / (1.f + std::exp(-g[i]))) * u[i];
}

bool iq128_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

bool iq128_down_supported(int type) noexcept {
    return type == 8 || type == 20 || type == 42;
}

void iq128_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1) {
    if (cpu_f16c_ok()) f16c::gu_dispatch(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else plain::gu_dispatch(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq128_down_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                     float* const* out, int r0, int r1) {
    if (cpu_f16c_ok()) f16c::down_dispatch(type, w, row_bytes, n, hq, nt, out, r0, r1);
    else plain::down_dispatch(type, w, row_bytes, n, hq, nt, out, r0, r1);
}

void q8_0_quant_avx1(const float* x, void* vy, int64_t k) {
    if (cpu_f16c_ok()) f16c::q8_0_quant_impl(x, vy, k);
    else plain::q8_0_quant_impl(x, vy, k);
}

int q8_0_quant_bf16_avx1_checked(const uint16_t* x, void* vy, int64_t k) {
    if (k <= 0 || (k % QK8_0) != 0) return 1;
    if (cpu_f16c_ok()) return f16c::q8_0_quant_bf16_checked_impl(x, vy, k);
    return plain::q8_0_quant_bf16_checked_impl(x, vy, k);
}

int q8k_quant_bf16_avx1_checked(const uint16_t* x, void* vy, int64_t k) {
    if (k <= 0 || (k % QK_K) != 0) return 1;
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const __m128i inf_mask = _mm_set1_epi16(0x7F80);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128 magic = _mm_set1_ps(12582912.f);
    const __m128i mant = _mm_set1_epi32(0x007fffff), off = _mm_set1_epi32(0x00400000);
    const __m128i c127 = _mm_set1_epi32(127);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        __m128i any_bad = _mm_setzero_si128();
        for (int j = 0; j < QK_K; j += 32) {
            const __m128i r0 = _mm_loadu_si128((const __m128i*) (x + j + 0));
            const __m128i r1 = _mm_loadu_si128((const __m128i*) (x + j + 8));
            const __m128i r2 = _mm_loadu_si128((const __m128i*) (x + j + 16));
            const __m128i r3 = _mm_loadu_si128((const __m128i*) (x + j + 24));
            any_bad = _mm_or_si128(any_bad, _mm_cmpeq_epi16(_mm_and_si128(r0, inf_mask), inf_mask));
            any_bad = _mm_or_si128(any_bad, _mm_cmpeq_epi16(_mm_and_si128(r1, inf_mask), inf_mask));
            any_bad = _mm_or_si128(any_bad, _mm_cmpeq_epi16(_mm_and_si128(r2, inf_mask), inf_mask));
            any_bad = _mm_or_si128(any_bad, _mm_cmpeq_epi16(_mm_and_si128(r3, inf_mask), inf_mask));
            m0 = _mm256_max_ps(m0, _mm256_and_ps(bf16x8_to_fp32(r0), absm));
            m1 = _mm256_max_ps(m1, _mm256_and_ps(bf16x8_to_fp32(r1), absm));
            m2 = _mm256_max_ps(m2, _mm256_and_ps(bf16x8_to_fp32(r2), absm));
            m3 = _mm256_max_ps(m3, _mm256_and_ps(bf16x8_to_fp32(r3), absm));
        }
        if (!_mm_testz_si128(any_bad, any_bad)) return 1;
        const __m256 ma = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(ma), _mm256_extractf128_ps(ma, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0.f;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        const float d_chk = amax / 127.0f;
        if (!std::isfinite(127.0f / amax) || d_chk == 0.0f || !std::isfinite(1.0f / d_chk)) return 2;

        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const __m256 v = bf16x8_to_fp32(_mm_loadu_si128((const __m128i*) (x + j)));
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(v, absm), va, _CMP_EQ_OQ));
            if (msk) {
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                const uint32_t bits = (uint32_t) x[j + b] << 16;
                std::memcpy(&mx, &bits, 4);
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m128 vis = _mm_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            __m128i v[4];
            for (int q = 0; q < 2; ++q) {
                const __m256 x8 = bf16x8_to_fp32(_mm_loadu_si128((const __m128i*) (x + j + 8 * q)));
                const __m128 f_lo = _mm256_castps256_ps128(x8);
                const __m128 f_hi = _mm256_extractf128_ps(x8, 1);
                const __m128 halves[2] = {f_lo, f_hi};
                for (int h = 0; h < 2; ++h) {
                    __m128 p = _mm_mul_ps(vis, halves[h]);
#if defined(__GNUC__) && !defined(__clang__)
                    __asm__("" : "+x"(p));
#endif
                    const __m128 t = _mm_add_ps(p, magic);
                    __m128i vi = _mm_min_epi32(
                        _mm_sub_epi32(_mm_and_si128(_mm_castps_si128(t), mant), off), c127);
                    v[2 * q + h] = _mm_srai_epi32(_mm_slli_epi32(vi, 24), 24);
                }
            }
            __m128i s = _mm_add_epi32(_mm_add_epi32(v[0], v[1]), _mm_add_epi32(v[2], v[3]));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            y[i].bsums[j / 16] = (int16_t) _mm_cvtsi128_si32(s);
            _mm_storeu_si128((__m128i*) (y[i].qs + j),
                             _mm_packs_epi16(_mm_packs_epi32(v[0], v[1]), _mm_packs_epi32(v[2], v[3])));
        }
        y[i].d = 1.f / iscale;
    }
    return 0;
}

// ggml's quantize_row_q8_K_ref in SSE4.2/AVX1: byte-identical to quantize_row_q8_K_ref.
void q8k_quant_avx1(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const __m128 absm = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128 magic = _mm_set1_ps(12582912.f);
    const __m128i mant = _mm_set1_epi32(0x007fffff), off = _mm_set1_epi32(0x00400000);
    const __m128i c127 = _mm_set1_epi32(127);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m128 m = _mm_setzero_ps();
        for (int j = 0; j < QK_K; j += 4) m = _mm_max_ps(_mm_and_ps(_mm_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(m, _mm_movehl_ps(m, m));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.f;
        const __m128 va = _mm_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 4) {
            const int msk = _mm_movemask_ps(_mm_cmpeq_ps(_mm_and_ps(_mm_loadu_ps(x + j), absm), va));
            if (msk) {
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m128 vis = _mm_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            __m128i v[4];
            for (int q = 0; q < 4; ++q) {
                __m128 p = _mm_mul_ps(vis, _mm_loadu_ps(x + j + 4 * q));
#if defined(__GNUC__) && !defined(__clang__)
                __asm__("" : "+x"(p));
#endif
                const __m128 t = _mm_add_ps(p, magic);
                v[q] = _mm_min_epi32(_mm_sub_epi32(_mm_and_si128(_mm_castps_si128(t), mant), off), c127);
                v[q] = _mm_srai_epi32(_mm_slli_epi32(v[q], 24), 24);
            }
            __m128i s = _mm_add_epi32(_mm_add_epi32(v[0], v[1]), _mm_add_epi32(v[2], v[3]));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            y[i].bsums[j / 16] = (int16_t) _mm_cvtsi128_si32(s);
            _mm_storeu_si128((__m128i*) (y[i].qs + j),
                             _mm_packs_epi16(_mm_packs_epi32(v[0], v[1]), _mm_packs_epi32(v[2], v[3])));
        }
        y[i].d = 1 / iscale;
    }
}

}  // namespace strata::kernels::cpu
