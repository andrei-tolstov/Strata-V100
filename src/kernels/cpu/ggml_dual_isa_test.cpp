// src/kernels/cpu/ggml_dual_isa_test.cpp - tests runtime dual-ISA ggml-cpu dispatch and dot parity.
#include "ggml_dual_isa.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
        }
    }
}

}  // namespace

int main() {
    ggml_cpu_init();
    const cpu::GgmlDualIsaKind kind = cpu::ggml_dual_isa_active();
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    if (cpu::cpu_avx2_ok()) {
        if (kind != cpu::GgmlDualIsaKind::Avx2) { std::printf("FAIL expected Avx2\n"); return 1; }
    } else if (cpu::cpu_avx1_ok() && cpu::cpu_f16c_ok()) {
        if (kind != cpu::GgmlDualIsaKind::Avx1) { std::printf("FAIL expected Avx1\n"); return 1; }
    } else {
        if (kind != cpu::GgmlDualIsaKind::Base) { std::printf("FAIL expected Base\n"); return 1; }
    }
#endif

    // Check dispatched vec_dot vs ggml_get_type_traits_cpu for Flash-Next & standard formats
    const int types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ1_M, GGML_TYPE_Q2_0
    };
    constexpr int kN = 512;
    uint64_t seed = 0x13572468ull;
    std::vector<float> act_f(kN);
    for (int i = 0; i < kN; ++i) act_f[(size_t) i] = (float) ((mix(seed) >> 40) * 0x1p-24 * 2.0 - 1.0);

    for (int ti : types) {
        const ggml_type t = (ggml_type) ti;
        const auto* tr = ggml_get_type_traits_cpu(t);
        const ggml_vec_dot_t ref_dot = tr->vec_dot;
        const ggml_vec_dot_t dis_dot = cpu::ggml_dual_isa_vec_dot(ti);
        const ggml_from_float_t ref_q = ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float;
        const ggml_from_float_t dis_q = cpu::ggml_dual_isa_from_float((int) tr->vec_dot_type);
        if (!ref_dot || !dis_dot || !ref_q || !dis_q) {
            std::printf("FAIL null traits for type %d\n", ti);
            return 1;
        }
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
            return 1;
        }
    }

    // Exercise native_gu_rows with STRATA_NO_IQ128 fallback (e.g. IQ1_M) cleanly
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

    std::printf("ggml_dual_isa_test: active=%d, all %zu formats passed\n",
                (int) kind, sizeof(types) / sizeof(types[0]));
    return 0;
}
