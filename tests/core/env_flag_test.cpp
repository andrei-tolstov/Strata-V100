#include "strata/core/env_flag.hpp"
#include <cstdio>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-56s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    std::printf("env_flag_test\n");
    check(!env_flag_is_1(nullptr), "is_1(nullptr) == false");
    check(!env_flag_is_1(""), "is_1(\"\") == false");
    check(!env_flag_is_1("0"), "is_1(\"0\") == false");
    check(env_flag_is_1("1"), "is_1(\"1\") == true");
    check(env_flag_is_1("10"), "is_1(\"10\") == true");
    check(!env_flag_is_1("2"), "is_1(\"2\") == false");

    check(!env_flag_is_exact_1(nullptr), "is_exact_1(nullptr) == false");
    check(!env_flag_is_exact_1(""), "is_exact_1(\"\") == false");
    check(!env_flag_is_exact_1("0"), "is_exact_1(\"0\") == false");
    check(env_flag_is_exact_1("1"), "is_exact_1(\"1\") == true");
    check(!env_flag_is_exact_1("10"), "is_exact_1(\"10\") == false");

    check(!env_flag_is_1_or_2(nullptr), "is_1_or_2(nullptr) == false");
    check(!env_flag_is_1_or_2("0"), "is_1_or_2(\"0\") == false");
    check(env_flag_is_1_or_2("1"), "is_1_or_2(\"1\") == true");
    check(env_flag_is_1_or_2("2"), "is_1_or_2(\"2\") == true");
    check(!env_flag_is_1_or_2("3"), "is_1_or_2(\"3\") == false");

    if (fails) {
        std::printf("env_flag_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("env_flag_test: all passed\n");
    return 0;
}
