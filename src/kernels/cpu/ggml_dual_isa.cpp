// src/kernels/cpu/ggml_dual_isa.cpp - runtime dispatch for Dual-ISA ggml-cpu quants.
#include "ggml_dual_isa.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <mutex>

#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
extern "C" {
#define STRATA_DECL_GGML_DOT(NAME)                                                                                    \
    void NAME##_strata_avx1(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,       \
                            int nrc);                                                                               \
    void NAME##_strata_avx2(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by,       \
                            int nrc)

#define STRATA_DECL_GGML_Q(NAME)                                                                                      \
    void NAME##_strata_avx1(const float* x, void* vy, int64_t k);                                                     \
    void NAME##_strata_avx2(const float* x, void* vy, int64_t k)

STRATA_DECL_GGML_Q(quantize_row_q8_0);
STRATA_DECL_GGML_Q(quantize_row_q8_1);
STRATA_DECL_GGML_Q(quantize_row_q8_K);

STRATA_DECL_GGML_DOT(ggml_vec_dot_q1_0_q8_0);
#if defined(STRATA_DUAL_ISA_HAS_Q2_0) && STRATA_DUAL_ISA_HAS_Q2_0
STRATA_DECL_GGML_DOT(ggml_vec_dot_q2_0_q8_0);
#endif
STRATA_DECL_GGML_DOT(ggml_vec_dot_q4_0_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q4_1_q8_1);
STRATA_DECL_GGML_DOT(ggml_vec_dot_mxfp4_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_nvfp4_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q5_0_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q5_1_q8_1);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q8_0_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_tq1_0_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_tq2_0_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q2_K_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q3_K_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q4_K_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q5_K_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_q6_K_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq2_xxs_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq2_xs_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq2_s_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq3_xxs_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq3_s_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq1_s_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq1_m_q8_K);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq4_nl_q8_0);
STRATA_DECL_GGML_DOT(ggml_vec_dot_iq4_xs_q8_K);

#undef STRATA_DECL_GGML_DOT
#undef STRATA_DECL_GGML_Q
}
#endif

namespace strata::kernels::cpu {
namespace {

void ensure_ggml_cpu_init() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

const ggml_type_traits_cpu* base_traits(int type) {
    ensure_ggml_cpu_init();
    if (type < 0 || type >= (int) GGML_TYPE_COUNT) return nullptr;
    return ggml_get_type_traits_cpu((ggml_type) type);
}

}  // namespace

GgmlDualIsaKind ggml_dual_isa_active() noexcept {
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    if (cpu_avx2_ok()) return GgmlDualIsaKind::Avx2;
    if (cpu_avx1_ok() && cpu_f16c_ok()) return GgmlDualIsaKind::Avx1;
#endif
    return GgmlDualIsaKind::Base;
}

ggml_vec_dot_t ggml_dual_isa_vec_dot(int type) noexcept {
    ensure_ggml_cpu_init();
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    const GgmlDualIsaKind isa = ggml_dual_isa_active();
    if (isa != GgmlDualIsaKind::Base) {
        const bool a2 = (isa == GgmlDualIsaKind::Avx2);
        switch (type) {
            case GGML_TYPE_Q4_0:    return a2 ? ggml_vec_dot_q4_0_q8_0_strata_avx2    : ggml_vec_dot_q4_0_q8_0_strata_avx1;
            case GGML_TYPE_Q4_1:    return a2 ? ggml_vec_dot_q4_1_q8_1_strata_avx2    : ggml_vec_dot_q4_1_q8_1_strata_avx1;
            case GGML_TYPE_Q5_0:    return a2 ? ggml_vec_dot_q5_0_q8_0_strata_avx2    : ggml_vec_dot_q5_0_q8_0_strata_avx1;
            case GGML_TYPE_Q5_1:    return a2 ? ggml_vec_dot_q5_1_q8_1_strata_avx2    : ggml_vec_dot_q5_1_q8_1_strata_avx1;
            case GGML_TYPE_Q8_0:    return a2 ? ggml_vec_dot_q8_0_q8_0_strata_avx2    : ggml_vec_dot_q8_0_q8_0_strata_avx1;
            case GGML_TYPE_Q2_K:    return a2 ? ggml_vec_dot_q2_K_q8_K_strata_avx2    : ggml_vec_dot_q2_K_q8_K_strata_avx1;
            case GGML_TYPE_Q3_K:    return a2 ? ggml_vec_dot_q3_K_q8_K_strata_avx2    : ggml_vec_dot_q3_K_q8_K_strata_avx1;
            case GGML_TYPE_Q4_K:    return a2 ? ggml_vec_dot_q4_K_q8_K_strata_avx2    : ggml_vec_dot_q4_K_q8_K_strata_avx1;
            case GGML_TYPE_Q5_K:    return a2 ? ggml_vec_dot_q5_K_q8_K_strata_avx2    : ggml_vec_dot_q5_K_q8_K_strata_avx1;
            case GGML_TYPE_Q6_K:    return a2 ? ggml_vec_dot_q6_K_q8_K_strata_avx2    : ggml_vec_dot_q6_K_q8_K_strata_avx1;
            case GGML_TYPE_IQ2_XXS: return a2 ? ggml_vec_dot_iq2_xxs_q8_K_strata_avx2 : ggml_vec_dot_iq2_xxs_q8_K_strata_avx1;
            case GGML_TYPE_IQ2_XS:  return a2 ? ggml_vec_dot_iq2_xs_q8_K_strata_avx2  : ggml_vec_dot_iq2_xs_q8_K_strata_avx1;
            case GGML_TYPE_IQ2_S:   return a2 ? ggml_vec_dot_iq2_s_q8_K_strata_avx2   : ggml_vec_dot_iq2_s_q8_K_strata_avx1;
            case GGML_TYPE_IQ3_XXS: return a2 ? ggml_vec_dot_iq3_xxs_q8_K_strata_avx2 : ggml_vec_dot_iq3_xxs_q8_K_strata_avx1;
            case GGML_TYPE_IQ3_S:   return a2 ? ggml_vec_dot_iq3_s_q8_K_strata_avx2   : ggml_vec_dot_iq3_s_q8_K_strata_avx1;
            case GGML_TYPE_IQ1_S:   return a2 ? ggml_vec_dot_iq1_s_q8_K_strata_avx2   : ggml_vec_dot_iq1_s_q8_K_strata_avx1;
            case GGML_TYPE_IQ1_M:   return a2 ? ggml_vec_dot_iq1_m_q8_K_strata_avx2   : ggml_vec_dot_iq1_m_q8_K_strata_avx1;
            case GGML_TYPE_IQ4_NL:  return a2 ? ggml_vec_dot_iq4_nl_q8_0_strata_avx2  : ggml_vec_dot_iq4_nl_q8_0_strata_avx1;
            case GGML_TYPE_IQ4_XS:  return a2 ? ggml_vec_dot_iq4_xs_q8_K_strata_avx2  : ggml_vec_dot_iq4_xs_q8_K_strata_avx1;
            case GGML_TYPE_TQ1_0:   return a2 ? ggml_vec_dot_tq1_0_q8_K_strata_avx2   : ggml_vec_dot_tq1_0_q8_K_strata_avx1;
            case GGML_TYPE_TQ2_0:   return a2 ? ggml_vec_dot_tq2_0_q8_K_strata_avx2   : ggml_vec_dot_tq2_0_q8_K_strata_avx1;
            case GGML_TYPE_MXFP4:   return a2 ? ggml_vec_dot_mxfp4_q8_0_strata_avx2   : ggml_vec_dot_mxfp4_q8_0_strata_avx1;
            case GGML_TYPE_NVFP4:   return a2 ? ggml_vec_dot_nvfp4_q8_0_strata_avx2   : ggml_vec_dot_nvfp4_q8_0_strata_avx1;
            case GGML_TYPE_Q1_0:    return a2 ? ggml_vec_dot_q1_0_q8_0_strata_avx2    : ggml_vec_dot_q1_0_q8_0_strata_avx1;
#if defined(STRATA_DUAL_ISA_HAS_Q2_0) && STRATA_DUAL_ISA_HAS_Q2_0
            case GGML_TYPE_Q2_0:    return a2 ? ggml_vec_dot_q2_0_q8_0_strata_avx2    : ggml_vec_dot_q2_0_q8_0_strata_avx1;
#endif
            default: break;
        }
    }
#endif
    const auto* tr = base_traits(type);
    return tr ? tr->vec_dot : nullptr;
}

ggml_from_float_t ggml_dual_isa_from_float(int type) noexcept {
    ensure_ggml_cpu_init();
#if defined(STRATA_DUAL_ISA_GGML) && STRATA_DUAL_ISA_GGML
    const GgmlDualIsaKind isa = ggml_dual_isa_active();
    if (isa != GgmlDualIsaKind::Base) {
        const bool a2 = (isa == GgmlDualIsaKind::Avx2);
        switch (type) {
            case GGML_TYPE_Q8_0: return a2 ? quantize_row_q8_0_strata_avx2 : quantize_row_q8_0_strata_avx1;
            case GGML_TYPE_Q8_1: return a2 ? quantize_row_q8_1_strata_avx2 : quantize_row_q8_1_strata_avx1;
            case GGML_TYPE_Q8_K: return a2 ? quantize_row_q8_K_strata_avx2 : quantize_row_q8_K_strata_avx1;
            default: break;
        }
    }
#endif
    const auto* tr = base_traits(type);
    return tr ? tr->from_float : nullptr;
}

}  // namespace strata::kernels::cpu
