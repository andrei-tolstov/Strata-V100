// AVX2 + FMA + F16C translation unit of ggml-cpu x86 quants.
#define STRATA_GGML_RENAME(name) name##_strata_avx2
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
