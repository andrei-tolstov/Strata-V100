// src/kernels/cpu/ggml_dual_isa_test.cpp - tests runtime dual-ISA ggml-cpu dispatch and dot parity.
#include "ggml_dual_isa.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

uint64_t mix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float scalar_vec_dot_q8_0(int kN, const uint8_t* vx, const uint8_t* vy) {
    // Independent Q8_0 scalar dot reference (block layout: fp16 d + int8_t qs[32]).
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_0);
    const int nb = kN / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        ggml_fp16_t dx_h = 0, dy_h = 0;
        std::memcpy(&dx_h, vx + (size_t) b * bs, sizeof(dx_h));
        std::memcpy(&dy_h, vy + (size_t) b * bs, sizeof(dy_h));
        const float dx = ggml_fp16_to_fp32(dx_h);
        const float dy = ggml_fp16_to_fp32(dy_h);
        const int8_t* qx = (const int8_t*) (vx + (size_t) b * bs + 2);
        const int8_t* qy = (const int8_t*) (vy + (size_t) b * bs + 2);
        int isum = 0;
        for (int j = 0; j < 32; ++j) isum += (int) qx[j] * (int) qy[j];
        acc += (double) dx * (double) dy * (double) isum;
    }
    return (float) acc;
}

void fill_blocks(uint8_t* p, size_t bytes, ggml_type t, uint64_t& seed) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    const size_t bs = ggml_type_size(t);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        const float d = (0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f;
        const ggml_fp16_t h = ggml_fp32_to_fp16(d);
        std::memcpy(p + o, &h, 2);
        if (t == GGML_TYPE_Q5_1 && bs >= 4) {
            const ggml_fp16_t m = ggml_fp32_to_fp16(0.25e-3f);
            std::memcpy(p + o + 2, &m, 2);
        } else if ((t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) && bs >= 4) {
            const ggml_fp16_t dmin = ggml_fp32_to_fp16(0.25e-3f);
            std::memcpy(p + o + 2, &dmin, 2);
        } else if (t == GGML_TYPE_Q6_K && bs >= 2) {
            std::memcpy(p + o + bs - 2, &h, 2);
        } else if (t == GGML_TYPE_IQ1_M && bs >= 8) {
            // block_iq1_m reconstructs an fp16 scale from high nibbles of scales[0..3] (last 8 bytes):
            // force a finite positive normal exponent (0x34xx) so random bits cannot form NaN/Inf.
            p[o + bs - 1] = (uint8_t) ((p[o + bs - 1] & 0x0Fu) | 0x30u);
            p[o + bs - 3] = (uint8_t) ((p[o + bs - 3] & 0x0Fu) | 0x40u);
        }
    }
}

}  // namespace

int main() {
    ggml_cpu_init();
    int failures = 0;
    const cpu::GgmlDualIsaKind kind = cpu::ggml_dual_isa_active();
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    if (cpu::cpu_avx2_ok()) {
        if (kind != cpu::GgmlDualIsaKind::Avx2) { std::printf("FAIL expected Avx2\n"); ++failures; }
    } else if (cpu::cpu_avx1_ok() && cpu::cpu_f16c_ok()) {
        if (kind != cpu::GgmlDualIsaKind::Avx1) { std::printf("FAIL expected Avx1\n"); ++failures; }
    } else {
        if (kind != cpu::GgmlDualIsaKind::Base) { std::printf("FAIL expected Base\n"); ++failures; }
    }
#else
    if (kind != cpu::GgmlDualIsaKind::Base) { std::printf("FAIL expected Base without dual-ISA\n"); ++failures; }
#endif

    // Check dispatched vec_dot vs ggml_get_type_traits_cpu for Flash-Next & standard formats.
    // Note: Q2_0 is NOT in upstream llama.cpp arch/x86/quants.c, so it intentionally falls back to base_traits.
    const int all_types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ1_M, GGML_TYPE_Q2_0
    };
    size_t dispatched_checked = 0;
    constexpr int kN = 512;
    uint64_t seed = 0x13572468ull;
    std::vector<float> act_f(kN);
    for (int i = 0; i < kN; ++i) act_f[(size_t) i] = (float) ((mix(seed) >> 40) * 0x1p-24 * 2.0 - 1.0);

    for (int ti : all_types) {
        const ggml_type t = (ggml_type) ti;
#if defined(STRATA_DUAL_ISA_HAS_Q2_0) && STRATA_DUAL_ISA_HAS_Q2_0
        const bool q2_in_dual = true;
#else
        const bool q2_in_dual = false;
#endif
        const bool expect_dispatched = ((ti != GGML_TYPE_Q2_0) || q2_in_dual) && (kind != cpu::GgmlDualIsaKind::Base);
        const auto* tr = ggml_get_type_traits_cpu(t);
        const ggml_vec_dot_t ref_dot = tr->vec_dot;
        const ggml_vec_dot_t dis_dot = cpu::ggml_dual_isa_vec_dot(ti);
        const ggml_from_float_t ref_q = ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float;
        const ggml_from_float_t dis_q = cpu::ggml_dual_isa_from_float((int) tr->vec_dot_type);
        if (!ref_dot || !dis_dot || !ref_q || !dis_q) {
            std::printf("FAIL null traits for type %d\n", ti);
            ++failures;
            continue;
        }
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
        if (expect_dispatched) {
            ++dispatched_checked;
            if (dis_dot == ref_dot) {
                std::printf("FAIL type %d: dispatched dot == base ref_dot (vacuum dispatch)\n", ti);
                ++failures;
            }
        }
        if (kind != cpu::GgmlDualIsaKind::Base &&
            (tr->vec_dot_type == GGML_TYPE_Q8_0 || tr->vec_dot_type == GGML_TYPE_Q8_1 ||
             tr->vec_dot_type == GGML_TYPE_Q8_K) &&
            dis_q == ref_q) {
            std::printf("FAIL type %d: dispatched from_float == base ref_q (vacuum dispatch)\n", ti);
            ++failures;
        }
#else
        if (dis_dot != ref_dot || dis_q != ref_q) {
            std::printf("FAIL type %d: expected base traits in Base build\n", ti);
            ++failures;
        }
#endif
        std::vector<uint8_t> w(ggml_row_size(t, kN));
        fill_blocks(w.data(), w.size(), t, seed);
        std::vector<uint8_t> a_ref(ggml_row_size(tr->vec_dot_type, kN));
        std::vector<uint8_t> a_dis(ggml_row_size(tr->vec_dot_type, kN));
        ref_q(act_f.data(), a_ref.data(), kN);
        dis_q(act_f.data(), a_dis.data(), kN);
        float s_ref = 0.f, s_dis = 0.f;
        ref_dot(kN, &s_ref, 0, w.data(), 0, a_ref.data(), 0, 1);
        dis_dot(kN, &s_dis, 0, w.data(), 0, a_dis.data(), 0, 1);
        const double rel = std::fabs((double) s_dis - (double) s_ref) / (std::fabs((double) s_ref) + 1e-6);
        if (!(rel <= 1e-4)) {
            std::printf("FAIL type %d: ref=%.6g dis=%.6g rel=%.3e\n", ti, s_ref, s_dis, rel);
            ++failures;
        }
        if (ti == GGML_TYPE_Q8_0) {
            const float s_scalar = scalar_vec_dot_q8_0(kN, w.data(), a_dis.data());
            const double rel_sc = std::fabs((double) s_dis - (double) s_scalar) / (std::fabs((double) s_scalar) + 1e-6);
            if (!(rel_sc <= 1e-5)) {
                std::printf("FAIL Q8_0 vs independent scalar: scalar=%.6g dis=%.6g rel=%.3e\n",
                            s_scalar, s_dis, rel_sc);
                ++failures;
            }
        }
    }

    // Exercise native_gu_rows with STRATA_NO_IQ128 fallback (IQ1_M) and verify ff numerically.
    cpu::NativeFmt fmt;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, 512, 64, fmt, err)) {
        std::printf("FAIL native_fmt IQ1_M: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(fmt.bytes);
    fill_blocks(blob.data(), fmt.down_off, GGML_TYPE_IQ1_M, seed);
    fill_blocks(blob.data() + fmt.down_off, fmt.bytes - fmt.down_off, GGML_TYPE_IQ4_NL, seed);
    std::vector<uint8_t> act(fmt.act_bytes);
    cpu::native_quant_act(fmt, act_f.data(), act.data());
    std::vector<float> ff(64, 0.f);
    const void* actp[1] = {act.data()};
    float* ffp[1] = {ff.data()};
    cpu::native_gu_rows(fmt, blob.data(), actp, 1, ffp, 0, 64);
    {
        const ggml_vec_dot_t iq1m_ref_dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ1_M)->vec_dot;
        std::vector<float> ff_ref(64, 0.f);
        double num = 0.0, den = 0.0;
        for (int r = 0; r < 64; ++r) {
            float g = 0.f, u = 0.f;
            iq1m_ref_dot(512, &g, 0, blob.data() + (size_t) r * fmt.gu_row, 0, act.data(), 0, 1);
            iq1m_ref_dot(512, &u, 0, blob.data() + fmt.up_off + (size_t) r * fmt.gu_row, 0, act.data(), 0, 1);
            ff_ref[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
            num += std::fabs((double) ff[(size_t) r] - (double) ff_ref[(size_t) r]);
            den += std::fabs((double) ff_ref[(size_t) r]);
        }
        const double gu_rel = num / (den + 1e-6);
        if (!(gu_rel <= 1e-4)) {
            std::printf("FAIL native_gu_rows IQ1_M rel=%.3e\n", gu_rel);
            ++failures;
        }
    }

#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    const char* no_f16c = std::getenv("STRATA_NO_F16C");
    const bool expect_base = no_f16c != nullptr && std::atoi(no_f16c) != 0;
    if (kind == cpu::GgmlDualIsaKind::Base && !expect_base) {
        std::printf("ggml_dual_isa_test: active=0 (Base fallback on this host/env): SKIP, failures=%d\n", failures);
        return failures ? 1 : 77;
    }
#endif
    std::printf("ggml_dual_isa_test: active=%d, checked %zu dispatched + 1 fallback formats, failures=%d\n",
                (int) kind, dispatched_checked, failures);
    return failures ? 1 : 0;
}
