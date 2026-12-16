#include "strata/core/auto_cache.hpp"
#include <cstdio>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    std::printf("auto_cache_test\n");
    check(cap_auto_cache_slots(14365, 0, 10240) == 10240, "profile-less full-VRAM cap at n_layers * n_expert");
    check(cap_auto_cache_slots(4000, 0, 10240) == 4000, "partial-VRAM pass-through");
    check(cap_auto_cache_slots(14365, 5000, 10240) == 5000, "profile smaller than model caps first");
    check(cap_auto_cache_slots(14365, 10240, 10240) == 10240, "full profile matches model cap");
    check(cap_auto_cache_slots(8000, -1, -1) == 8000, "unknown profile and model count pass through");
    check(cap_auto_cache_slots(0, 100, 100) == 0, "zero slots stays zero");
    check(cap_auto_cache_slots(-5, 100, 100) == 0, "negative slots clamps to zero");
    if (fails) {
        std::printf("auto_cache_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("auto_cache_test: all passed\n");
    return 0;
}
