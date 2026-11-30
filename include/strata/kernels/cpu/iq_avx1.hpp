// include/strata/kernels/cpu/iq_avx1.hpp - AVX1 (SSE4.2 + AVX, no AVX2/FMA) multi-token expert rows
// for the older-CPU builds (STRATA_ISA_FLOOR=avx: Sandy/Ivy Bridge, Xeon E5 v1/v2, Bulldozer).
//
// The sibling of kq_avx1.cpp for the expert kernels: without these, every CPU expert on such a CPU runs on
// ggml-cpu's scalar `_generic` dots (every x86 i-quant dot is #if defined(__AVX2__)).  Everything these
// kernels need exists in 128-bit on that ISA: pshufb, sign_epi8 and maddubs are SSSE3, madd_epi16 is SSE2;
// the float accumulation is 128-bit SSE2 (no FMA).  No gathered variants: the non-gather Fmt32 decode of
// iq_avx2.cpp is the template and it is 128-bit-portable.
//
// Compiled for AVX (-mavx / /arch:AVX, see CMakeLists.txt) and called only behind cpu_avx1_ok(), so a CPU
// without AVX never reaches it.  The arithmetic is ggml's (the `_generic` references): a multi-token row is
// bit for bit the same kernel's single-token row for that token (#152), and rows match ggml-cpu's dot to
// rel <= 1e-5 (iq_avx1_parity checks both).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// gate/up formats with an AVX1 kernel: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
bool iq128_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// Activations are ggml's quantized form for the format (Q8_K for every format here), as in native_gu_rows.
void iq128_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);

/// down formats with an AVX1 kernel: Q8_0 (8), IQ4_NL (20), Q2_0 (42).  Activations: Q8_0 for all three.
bool iq128_down_supported(int ggml_type) noexcept;
void iq128_down_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                     float* const* out, int r0, int r1);

/// 8-wide AVX1 SwiGLU: out[i] = (g[i] / (1 + exp(-g[i]))) * u[i] without FMA.
void swiglu_avx1(const float* g, const float* u, float* out, int n);

/// ggml's quantize_row_q8_K (x86 runs the scalar reference), byte-identical, in SSE4.2/AVX1: the older CPUs'
/// copy of q8k_quant_avx2 (no 256-bit integer ops, no FMA).  q8k_quant_parity checks the bytes.
void q8k_quant_avx1(const float* x, void* y, int64_t n);

/// AVX1 FP32 -> Q8_0 quantizer matching quantize_row_q8_0_ref (uses F16C when cpu_f16c_ok()).
void q8_0_quant_avx1(const float* x, void* y, int64_t n);

/// Direct BF16 -> Q8_0 / Q8_K quantizers with fused NaN/Inf & scale-range checks:
/// returns 0 = ok, 1 = non-finite BF16 activation, 2 = non-finite or out-of-range block scale.
int q8_0_quant_bf16_avx1_checked(const uint16_t* x, void* y, int64_t n);
int q8k_quant_bf16_avx1_checked(const uint16_t* x, void* y, int64_t n);

}  // namespace strata::kernels::cpu
