// AVX2 + FMA + F16C translation unit of ggml-cpu x86 quants.
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
#error "ggml_quants_avx2.c must be compiled with AVX2+FMA+F16C"
#endif
#define STRATA_GGML_RENAME(name) name##_strata_avx2
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
