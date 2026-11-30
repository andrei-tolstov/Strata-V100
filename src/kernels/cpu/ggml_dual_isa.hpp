// src/kernels/cpu/ggml_dual_isa.hpp - runtime CPUID dispatch between AVX2 and AVX1+F16C ggml-cpu quants.
#pragma once

#include "ggml.h"
#include "ggml-cpu.h"

namespace strata::kernels::cpu {

enum class GgmlDualIsaKind {
    Base = 0,
    Avx1 = 1,
    Avx2 = 2,
};

/// Active ggml-cpu quant ISA selected by CPUID (respects STRATA_FORCE_ISA and STRATA_NO_F16C).
GgmlDualIsaKind ggml_dual_isa_active() noexcept;

/// Returns the ISA-dispatched vec_dot for `ggml_type`, or falls back to `ggml_get_type_traits_cpu(type)->vec_dot`.
ggml_vec_dot_t ggml_dual_isa_vec_dot(int ggml_type) noexcept;

/// Returns the ISA-dispatched from_float for `ggml_type`, or falls back to `ggml_get_type_traits_cpu(type)->from_float`.
ggml_from_float_t ggml_dual_isa_from_float(int ggml_type) noexcept;

}  // namespace strata::kernels::cpu
