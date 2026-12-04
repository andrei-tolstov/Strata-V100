// include/strata/kernels/cpu/nvfp4_avx1.hpp - NVFP4 expert rows in 128-bit integer / AVX1 float lanes,
// several tokens at once, for CPUs without AVX2/FMA (Sandy Bridge, Ivy Bridge / Xeon E5 v1/v2).
//
// Compiled for SSE4.2 + AVX without AVX2/FMA/F16C, and reached only behind !cpu_avx2_ok() && cpu_avx1_ok().
// Activations are Q8_0 (hardware F16C for Q8_0 block scales when cpu_f16c_ok(), soft FP16 otherwise).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Whether rows of `n` values fit the kernels (whole 64-value blocks, at most 64 of them).
bool nvfp4_128_fits(int n) noexcept;

/// Gate/up rows [r0, r1) for `nt` tokens: ff[t][r] = silu(s_gate * g) * (s_up * u), as nvfp4_256_gu_rows.
void nvfp4_128_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float s_gate, float s_up);

/// Plain rows [r0, r1) against `nt` Q8_0 activations of `n` values, times `scale`, as nvfp4_256_rows.
void nvfp4_128_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1, float scale = 1.f);

}  // namespace strata::kernels::cpu
