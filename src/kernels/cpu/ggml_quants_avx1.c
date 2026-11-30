// SSE4.2 + AVX1 + F16C translation unit of ggml-cpu x86 quants (no AVX2/FMA).
#define STRATA_GGML_RENAME(name) name##_strata_avx1
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
