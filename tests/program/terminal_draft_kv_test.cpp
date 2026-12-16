#include "strata/program/draft_kv_plan.hpp"

#include <array>
#include <cstdio>

int main() {
    using strata::program::draft_kv::finish_serial_window;
    // Two of four verifier inputs survived. The next-token input of row
    // zero agrees with the draft, but its source residual has changed.
    const std::array<int, 4> target_residual{10, 20, 30, 40};
    const std::array<int, 4> next_token{2, 3, 4, 5};
    const std::array<int, 4> speculative{102, 203, 304, 405};
    auto kv = speculative;
    int calls = 0;
    auto prefill = [&](int rows) {
        ++calls;
        if (rows != 2) return false;
        for (int i = 0; i < rows; ++i) kv[i] = target_residual[i] + next_token[i];
        return true;
    };
    if (!finish_serial_window(true, false, 2, prefill) || calls != 1 ||
        kv != std::array<int, 4>{12, 23, 304, 405}) {
        std::fputs("terminal catch-up must replace retained draft K/V and stop before the rejected suffix\n", stderr);
        return 1;
    }

    calls = 0;
    if (!finish_serial_window(true, false, 1, prefill) ||
        !finish_serial_window(false, false, 2, prefill) ||
        !finish_serial_window(true, true, 2, prefill) || calls != 0) {
        std::fputs("one kept row, a nonreusable prefix and a merged prompt must skip terminal catch-up\n", stderr);
        return 1;
    }
    if (finish_serial_window(true, false, 2, [](int) { return false; })) {
        std::fputs("a failed projection must prevent publication\n", stderr);
        return 1;
    }
    return 0;
}
