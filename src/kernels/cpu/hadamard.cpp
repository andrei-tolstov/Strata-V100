// src/kernels/cpu/hadamard.cpp - see include/strata/kernels/cpu/hadamard.hpp.
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu {
namespace {
HadamardSpec g_spec;
}

const HadamardSpec& hadamard_spec() { return g_spec; }
void hadamard_set(HadamardSpec h) { g_spec = std::move(h); }

const float* hadamard_signs(int width) {
    const auto it = g_spec.signs.find(width);
    return it == g_spec.signs.end() ? nullptr : it->second.data();
}

bool hadamard_parse(const std::string& path, int64_t n_layers, HadamardSpec& h, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = "cannot read " + path; return false; }
    h = HadamardSpec{};
    h.roles.assign((size_t) n_layers, 0);
    std::vector<uint8_t> seen((size_t) n_layers, 0);
    std::string line;
    bool versioned = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char tag[] = "# strata hadamard v";
            if (line.compare(0, sizeof tag - 1, tag) == 0) {
                if (std::atoi(line.c_str() + sizeof tag - 1) != 1) {
                    err = path + ": an unknown hadamard.txt version (this engine reads v1)";
                    return false;
                }
                versioned = true;
            }
            continue;
        }
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "block") {
            long long b = 0;
            if (!(ss >> b) || b < 2 || b > 4096 || (b & (b - 1)) != 0 || h.block) {
                err = path + ": a bad or repeated block line: " + line;
                return false;
            }
            h.block = (int) b;
        } else if (key == "signs") {
            long long w = 0;
            if (!(ss >> w) || w <= 0 || w > (1 << 20) || h.signs.count((int) w)) {
                err = path + ": a bad or repeated signs line";
                return false;
            }
            std::vector<float> v((size_t) w);
            for (auto& x : v) {
                int s = 0;
                if (!(ss >> s) || (s != 1 && s != -1)) { err = path + ": sign values must be +1 or -1"; return false; }
                x = (float) s;
            }
            std::string extra;
            if (ss >> extra) { err = path + ": a signs line longer than its width"; return false; }
            h.signs.emplace((int) w, std::move(v));
        } else if (key == "layer") {
            long long l = -1;
            int g = -1, u = -1, d = -1;
            if (!(ss >> l >> g >> u >> d) || l < 0 || l >= n_layers || (g | u | d) & ~1 || seen[(size_t) l]) {
                err = path + ": a bad or repeated layer line: " + line;
                return false;
            }
            if (g != u) {   // gate and up read one activation: a transform for one of them only is not runnable
                err = path + ": layer " + std::to_string(l) + " folds only one of gate/up";
                return false;
            }
            seen[(size_t) l] = 1;
            h.roles[(size_t) l] = (uint8_t) (g | (u << 1) | (d << 2));
        } else {
            err = path + ": an unknown line: " + line;
            return false;
        }
    }
    if (!versioned || h.block == 0) { err = path + ": no version header or no block line"; return false; }
    for (const auto& [w, v] : h.signs)
        if (w % h.block) { err = path + ": sign width " + std::to_string(w) + " is not whole blocks"; return false; }
    return true;
}

namespace {

#if defined(__x86_64__) || defined(_M_X64)
bool hadamard_avx1_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_NO_HADAMARD_AVX1");
        return cpu_avx1_ok() && (!e || e[0] != '1');
    }();
    return enabled;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx")))
#endif
void hadamard_rotate_avx1(float* x, int n, int block, const float* signs) noexcept {
    if (signs) {
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(signs + i)));
        }
        for (; i < n; ++i) x[i] *= signs[i];
    }
    const float scale = 1.0f / std::sqrt((float) block);
    if (block < 8) {
        for (int b0 = 0; b0 < n; b0 += block) {
            float* v = x + b0;
            for (int len = 1; len < block; len <<= 1)
                for (int i = 0; i < block; i += len << 1)
                    for (int j = i; j < i + len; ++j) {
                        const float a = v[j], c = v[j + len];
                        v[j] = a + c;
                        v[j + len] = a - c;
                    }
            for (int i = 0; i < block; ++i) v[i] *= scale;
        }
        return;
    }

    constexpr int S = (int) 0x80000000u;
    const __m256 sign1 = _mm256_castsi256_ps(_mm256_setr_epi32(0, S, 0, S, 0, S, 0, S));
    const __m256 sign2 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, S, S, 0, 0, S, S));
    const __m256 sign4 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, 0, S, S, S, S));
    const __m256 vscale = _mm256_set1_ps(scale);

    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (int i = 0; i < block; i += 8) {
            __m256 r = _mm256_loadu_ps(v + i);
            // len = 1 butterfly inside 8-float register
            const __m256 ev1 = _mm256_permute_ps(r, 0xA0);
            const __m256 od1 = _mm256_permute_ps(r, 0xF5);
            r = _mm256_add_ps(ev1, _mm256_xor_ps(od1, sign1));
            // len = 2 butterfly inside 8-float register
            const __m256 lo2 = _mm256_permute_ps(r, 0x44);
            const __m256 hi2 = _mm256_permute_ps(r, 0xEE);
            r = _mm256_add_ps(lo2, _mm256_xor_ps(hi2, sign2));
            // len = 4 butterfly across 128-bit lanes
            const __m256 lo4 = _mm256_permute2f128_ps(r, r, 0x00);
            const __m256 hi4 = _mm256_permute2f128_ps(r, r, 0x11);
            r = _mm256_add_ps(lo4, _mm256_xor_ps(hi4, sign4));
            if (block == 8) r = _mm256_mul_ps(r, vscale);
            _mm256_storeu_ps(v + i, r);
        }
        const int last_len = block >> 1;
        for (int len = 8; len < block; len <<= 1) {
            const bool is_last = (len == last_len);
            for (int i = 0; i < block; i += len << 1) {
                for (int j = i; j < i + len; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + j);
                    const __m256 c = _mm256_loadu_ps(v + j + len);
                    __m256 s = _mm256_add_ps(a, c);
                    __m256 d = _mm256_sub_ps(a, c);
                    if (is_last) {
                        s = _mm256_mul_ps(s, vscale);
                        d = _mm256_mul_ps(d, vscale);
                    }
                    _mm256_storeu_ps(v + j, s);
                    _mm256_storeu_ps(v + j + len, d);
                }
            }
        }
    }
}
#endif

}  // namespace

void hadamard_rotate(float* x, int n, int block, const float* signs) {
#if defined(__x86_64__) || defined(_M_X64)
    if (hadamard_avx1_enabled() && n > 0 && block >= 2 && (n % block) == 0) {
        hadamard_rotate_avx1(x, n, block, signs);
        return;
    }
#endif
    if (signs)
        for (int i = 0; i < n; ++i) x[i] *= signs[i];
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        // the in-place fast Walsh-Hadamard transform in natural (Sylvester) order: entry (-1)^popcount(r & c)
        for (int len = 1; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < block; ++i) v[i] *= scale;
    }
}

}  // namespace strata::kernels::cpu
