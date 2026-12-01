// src/kernels/cpu/ggml_quants_rename.h - symbol renamer so ggml-cpu/arch/x86/quants.c can be compiled
// twice into one binary (AVX1+F16C and AVX2+FMA+F16C) without colliding with each other or with libggml-cpu.
#ifndef STRATA_GGML_RENAME
#error "STRATA_GGML_RENAME(name) must be defined before including ggml_quants_rename.h"
#endif

#define quantize_row_q8_0          STRATA_GGML_RENAME(quantize_row_q8_0)
#define quantize_row_q8_1          STRATA_GGML_RENAME(quantize_row_q8_1)
#define quantize_row_q8_K          STRATA_GGML_RENAME(quantize_row_q8_K)

#define ggml_vec_dot_q1_0_q8_0     STRATA_GGML_RENAME(ggml_vec_dot_q1_0_q8_0)
// Present in patched ggml (e.g. Strata fork); harmless macro if absent in upstream 3cf03257 arch/x86/quants.c.
#define ggml_vec_dot_q2_0_q8_0     STRATA_GGML_RENAME(ggml_vec_dot_q2_0_q8_0)
#define ggml_vec_dot_q4_0_q8_0     STRATA_GGML_RENAME(ggml_vec_dot_q4_0_q8_0)
#define ggml_vec_dot_q4_1_q8_1     STRATA_GGML_RENAME(ggml_vec_dot_q4_1_q8_1)
#define ggml_vec_dot_mxfp4_q8_0    STRATA_GGML_RENAME(ggml_vec_dot_mxfp4_q8_0)
#define ggml_vec_dot_nvfp4_q8_0    STRATA_GGML_RENAME(ggml_vec_dot_nvfp4_q8_0)
#define ggml_vec_dot_q5_0_q8_0     STRATA_GGML_RENAME(ggml_vec_dot_q5_0_q8_0)
#define ggml_vec_dot_q5_1_q8_1     STRATA_GGML_RENAME(ggml_vec_dot_q5_1_q8_1)
#define ggml_vec_dot_q8_0_q8_0     STRATA_GGML_RENAME(ggml_vec_dot_q8_0_q8_0)
#define ggml_vec_dot_tq1_0_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_tq1_0_q8_K)
#define ggml_vec_dot_tq2_0_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_tq2_0_q8_K)
#define ggml_vec_dot_q2_K_q8_K     STRATA_GGML_RENAME(ggml_vec_dot_q2_K_q8_K)
#define ggml_vec_dot_q3_K_q8_K     STRATA_GGML_RENAME(ggml_vec_dot_q3_K_q8_K)
#define ggml_vec_dot_q4_K_q8_K     STRATA_GGML_RENAME(ggml_vec_dot_q4_K_q8_K)
#define ggml_vec_dot_q5_K_q8_K     STRATA_GGML_RENAME(ggml_vec_dot_q5_K_q8_K)
#define ggml_vec_dot_q6_K_q8_K     STRATA_GGML_RENAME(ggml_vec_dot_q6_K_q8_K)
#define ggml_vec_dot_iq2_xxs_q8_K  STRATA_GGML_RENAME(ggml_vec_dot_iq2_xxs_q8_K)
#define ggml_vec_dot_iq2_xs_q8_K   STRATA_GGML_RENAME(ggml_vec_dot_iq2_xs_q8_K)
#define ggml_vec_dot_iq2_s_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_iq2_s_q8_K)
#define ggml_vec_dot_iq3_xxs_q8_K  STRATA_GGML_RENAME(ggml_vec_dot_iq3_xxs_q8_K)
#define ggml_vec_dot_iq3_s_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_iq3_s_q8_K)
#define ggml_vec_dot_iq1_s_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_iq1_s_q8_K)
#define ggml_vec_dot_iq1_m_q8_K    STRATA_GGML_RENAME(ggml_vec_dot_iq1_m_q8_K)
#define ggml_vec_dot_iq4_nl_q8_0   STRATA_GGML_RENAME(ggml_vec_dot_iq4_nl_q8_0)
#define ggml_vec_dot_iq4_xs_q8_K   STRATA_GGML_RENAME(ggml_vec_dot_iq4_xs_q8_K)
