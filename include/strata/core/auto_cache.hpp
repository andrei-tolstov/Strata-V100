#pragma once
#include <cstdint>

namespace strata::core {

/// Upper bound on automatic expert-cache slots (`--expert-cache auto`): capped by the loaded profile when
/// present, and never above the model's total `(layer, expert)` count (`n_layers * n_expert`). Without the
/// model cap, a profile-less pack on a card where all experts fit allocates phantom slots that can never be
/// filled, wasting VRAM and starving downstream prefill buffers.
inline int64_t cap_auto_cache_slots(int64_t slots, int64_t profile_slots, int64_t model_experts) {
    if (slots <= 0) return 0;
    if (profile_slots > 0 && slots > profile_slots) slots = profile_slots;
    if (model_experts > 0 && slots > model_experts) slots = model_experts;
    return slots;
}

}  // namespace strata::core
