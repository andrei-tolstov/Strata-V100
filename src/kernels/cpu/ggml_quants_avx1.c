// SSE4.2 + AVX1 + F16C translation unit of ggml-cpu x86 quants (no AVX2/FMA).
#if !defined(__AVX__) || !defined(__F16C__) || defined(__AVX2__) || defined(__FMA__)
#error "ggml_quants_avx1.c must be compiled with AVX+F16C and without AVX2/FMA"
#endif
#define STRATA_GGML_RENAME(name) name##_strata_avx1
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
