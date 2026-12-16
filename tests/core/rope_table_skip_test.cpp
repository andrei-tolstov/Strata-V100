#include "strata/core/rope_table_skip.hpp"
#include <cstdio>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    std::printf("rope_table_skip_test\n");
    check(qsa_rope_table_needed(false, true, true, false), "skip off keeps RoPE table even when both native");
    check(!qsa_rope_table_needed(true, true, true, false), "skip on + both native + table opt-in off omits table");
    check(qsa_rope_table_needed(true, true, true, true), "STRATA_ROPE_TABLE=1 overrides skip and keeps table");
    check(qsa_rope_table_needed(true, false, true, false), "non-native rope keeps table");
    check(qsa_rope_table_needed(true, true, false, false), "non-native indexer keeps table");
    check(qsa_rope_table_needed(true, false, false, false), "both non-native keeps table");
    if (fails) {
        std::printf("rope_table_skip_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("rope_table_skip_test: all passed\n");
    return 0;
}
