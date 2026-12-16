// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) speed-ups ported from
// alesha-pro/Strata qwen4-opt (0d42d69f1a) via upstream Strata a389331b9.
//
// cmake/strata_geometry.cmake defines STRATA_Q4_OPT for the q4_lite CUDA build only. Every other
// build compiles the text it had before and q4_opt_enabled() is a constant false there. In a
// q4_lite build STRATA_Q4_OPT=0 in the environment turns the new paths off again, so the same
// binary can be A/B tested against the old kernels.
#pragma once

#include <cstdlib>

namespace strata::core {

#if defined(STRATA_Q4_OPT)
inline bool q4_opt_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

#if defined(__CUDACC__)
// Device kernels cannot read the environment. The 2048-wide unroll is bitwise, so the compile-time
// shape is enough here; STRATA_Q4_OPT=0 still switches the host-side router/plan paths off.
__host__ __device__ __forceinline__ bool q4_opt_kernel_fast() {
#if defined(STRATA_Q4_OPT)
    return true;
#else
    return false;
#endif
}
#else
inline bool q4_opt_kernel_fast() { return false; }
#endif

/// The top-k on logits rounds its weights differently from router_top10: a lossy part.
inline bool q4_opt_lossy() { return q4_opt_enabled(); }

/// The fused 256 x 8 router (and its fused resident plan) exist for this shape only.
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_lossy() && n_expert == 256 && k == 8; }

/// Upstream's no-drafter one-token windows: on by default here (it is the measured prefill win),
/// STRATA_Q4_NO_DRAFT_T1=0 restores the old four-token empty-draft windows.
inline bool q4_no_draft_t1() {
    const char* v = std::getenv("STRATA_Q4_NO_DRAFT_T1");
    return v == nullptr || v[0] != '0';
}

}  // namespace strata::core
