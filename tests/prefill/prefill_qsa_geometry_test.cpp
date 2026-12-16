// Verify the compiled QSA query/gate geometry, including packed
// and padded output strides. No model weights are required.
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

constexpr auto G = strata::core::kCompiledGeometry;
constexpr int64_t NH = G.n_head;
constexpr int64_t HD = G.head_dim;
constexpr int64_t Q = NH * HD;
constexpr int64_t QF = 2 * Q;

constexpr float FLOAT_CANARY = -12345.0f;
constexpr uint16_t HALF_CANARY = 0x7e55;
constexpr size_t PREFIX = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

float value(uint16_t x) {
    return __half2float(std::bit_cast<__half>(x));
}

uint16_t half(float x) {
    return std::bit_cast<uint16_t>(__float2half_rn(x));
}

template<class T>
struct Device {
    T* ptr = nullptr;

    explicit Device(size_t n) {
        check(cudaMalloc(&ptr, n * sizeof(T)));
    }

    ~Device() {
        (void) cudaFree(ptr);
    }

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const std::vector<T>& x) {
        check(cudaMemcpy(ptr, x.data(),
                         x.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
    }

    void download(std::vector<T>& x) {
        check(cudaMemcpy(x.data(), ptr,
                         x.size() * sizeof(T),
                         cudaMemcpyDeviceToHost));
    }
};

int run_case(int64_t T, int64_t padding) {
    const int64_t ld = Q + padding;

    // Include enough guard space to detect the old Flash-Next
    // indexing on q4_lite without an illegal memory access.
    const size_t guard =
        static_cast<size_t>(T * 24 * 512 + 256);

    std::vector<float> qf(
        PREFIX + T * QF + guard, FLOAT_CANARY);
    std::vector<float> attn(
        PREFIX + T * Q + guard, FLOAT_CANARY);
    std::vector<float> expected(T * Q);
    std::vector<float> expected_gate(T * Q);

    // Independent scalar reference, expressed as token/head/dim
    // loops rather than the kernels' flattened thread indexing.
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < NH; ++h) {
            for (int64_t d = 0; d < HD; ++d) {
                const size_t i = (t * NH + h) * HD + d;
                const size_t base =
                    PREFIX + (t * NH + h) * (2 * HD);

                const float query =
                    ((t * 131 + h * 37 + d * 17) % 4093
                     - 2046) / 256.0f;

                const float gate =
                    ((t * 29 + h * 13 + d * 7) % 129
                     - 64) / 8.0f;

                const float a =
                    ((t * 43 + h * 19 + d * 11) % 127
                     - 63) / 16.0f;

                qf[base + d] = query;
                qf[base + HD + d] = gate;
                attn[PREFIX + i] = a;

                expected[i] = query;

                const double sigmoid =
                    1.0 / (1.0 + std::exp(-double(gate)));

                expected_gate[i] =
                    value(half(static_cast<float>(
                        double(a) * sigmoid)));
            }
        }
    }

    std::vector<float> q(
        PREFIX + T * Q + guard, FLOAT_CANARY);

    std::vector<uint16_t> out(
        PREFIX + T * ld + guard, HALF_CANARY);

    Device<float> dqf(qf.size());
    Device<float> da(attn.size());
    Device<float> dq(q.size());
    Device<uint16_t> dout(out.size());

    dqf.upload(qf);
    da.upload(attn);
    dq.upload(q);
    dout.upload(out);

    strata::prefill::split_q(
        dqf.ptr + PREFIX,
        dq.ptr + PREFIX,
        T, nullptr);

    check(cudaDeviceSynchronize());

    strata::prefill::gate_attn(
        da.ptr + PREFIX,
        dqf.ptr + PREFIX,
        dout.ptr + PREFIX,
        T, nullptr,
        padding ? ld : 0);

    check(cudaDeviceSynchronize());

    dq.download(q);
    dout.download(out);

    size_t query_errors = 0;
    size_t gate_errors = 0;
    size_t guard_errors = 0;
    size_t input_errors = 0;
    float max_gate_error = 0.0f;

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < Q; ++j) {
            const size_t i = t * Q + j;

            if (q[PREFIX + i] != expected[i])
                ++query_errors;

            const float actual =
                value(out[PREFIX + t * ld + j]);

            const float delta =
                std::fabs(actual - expected_gate[i]);

            // Allow normal FP32 sigmoid arithmetic differences
            // around FP16 rounding boundaries.
            const float tolerance =
                1e-7f + 1e-3f * std::fabs(expected_gate[i]);

            if (!std::isfinite(actual) || delta > tolerance)
                ++gate_errors;

            if (std::isfinite(delta))
                max_gate_error =
                    std::max(max_gate_error, delta);
        }

        for (int64_t j = Q; j < ld; ++j)
            if (out[PREFIX + t * ld + j] != HALF_CANARY)
                ++guard_errors;
    }

    for (size_t i = 0; i < PREFIX; ++i) {
        if (q[i] != FLOAT_CANARY) ++guard_errors;
        if (out[i] != HALF_CANARY) ++guard_errors;
    }

    for (size_t i = PREFIX + T * Q; i < q.size(); ++i)
        if (q[i] != FLOAT_CANARY) ++guard_errors;

    for (size_t i = PREFIX + T * ld; i < out.size(); ++i)
        if (out[i] != HALF_CANARY) ++guard_errors;

    std::vector<float> qf_after(qf.size());
    std::vector<float> attn_after(attn.size());

    dqf.download(qf_after);
    da.download(attn_after);

    for (size_t i = 0; i < qf.size(); ++i)
        if (qf_after[i] != qf[i]) ++input_errors;

    for (size_t i = 0; i < attn.size(); ++i)
        if (attn_after[i] != attn[i]) ++input_errors;

    std::printf(
        "QSA %s T=%lld heads=%lld dim=%lld ld=%lld: "
        "query_errors=%zu gate_errors=%zu "
        "guard_errors=%zu input_errors=%zu "
        "max_gate_error=%.9g\n",
        strata::core::kGeometryName,
        static_cast<long long>(T),
        static_cast<long long>(NH),
        static_cast<long long>(HD),
        static_cast<long long>(ld),
        query_errors, gate_errors,
        guard_errors, input_errors,
        static_cast<double>(max_gate_error));

    return (query_errors || gate_errors ||
            guard_errors || input_errors) ? 1 : 0;
}

}  // namespace

int main() {
    int devices = 0;

    if (cudaGetDeviceCount(&devices) != cudaSuccess ||
        devices == 0) {
        std::puts("SKIP: no GPU device");
        return 77;
    }

    try {
        int failures = 0;

        for (int64_t T : {1, 7, 64, 129}) {
            failures += run_case(T, 0);
            failures += run_case(T, 64);
        }

        std::printf("QSA geometry: %d/8 cases passed\n",
                    8 - failures);

        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "QSA geometry: %s\n", e.what());
        return 1;
    }
}
