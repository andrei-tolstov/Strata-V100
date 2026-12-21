#include "strata/core/mtp_head_rule.hpp"
#include <cstdio>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    std::printf("mtp_head_rule_test\n");
    // IQ4_XS row at n_embd=2560 is 1360 B, whereas Q4_0 is 2560/32 * 18 = 1440 B.
    check(mtp_draft_head_row_cap(1360, 2560, true) == 1440, "IQ4_XS head + --mtp-q4 expands to Q4_0 row (1440 B)");
    check(mtp_draft_head_row_cap(1360, 2560, false) == 1360, "IQ4_XS head without --mtp-q4 keeps 1360 B");
    // Q6_K row at n_embd=2560 is 2100 B (> 1440 B Q4_0).
    check(mtp_draft_head_row_cap(2100, 2560, true) == 2100, "Q6_K head + --mtp-q4 keeps wider head row (2100 B)");
    // Non-multiple of 32 or zero n_embd falls back to head_row_bytes.
    check(mtp_draft_head_row_cap(1360, 0, true) == 1360, "zero n_embd keeps head_row_bytes");
    check(mtp_draft_head_row_cap(1360, 2550, true) == 1360, "non-multiple-of-32 n_embd keeps head_row_bytes");
    if (fails) {
        std::printf("mtp_head_rule_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("mtp_head_rule_test: all passed\n");
    return 0;
}
