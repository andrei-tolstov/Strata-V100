// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (nc_device_sm_version(0) < 70) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_70)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_parallel_for_exception_safety() {
    // Review finding 1: a throw inside the work function must propagate to the caller after every worker
    // is joined (no std::terminate from destroying a joinable thread during unwinding), and a normal run
    // must visit every index exactly once.
    bool ok = true;
    {
        std::atomic<int> sum{0};
        nc_parallel_for(1000, 8, [&](int i) { sum += i; });
        const int got = sum.load();
        const int want = 999 * 1000 / 2;
        if (got != want) { std::printf("[FAIL] parallel_for sum %d != %d\n", got, want); ok = false; }
    }
    {
        // fn throws on a specific index: the exception must surface, not terminate.
        bool caught = false;
        try {
            nc_parallel_for(500, 8, [&](int i) { if (i == 250) throw std::runtime_error("boom"); });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) { std::printf("[FAIL] parallel_for should propagate a worker throw\n"); ok = false; }
    }
    {
        // count <= 1 and n_thr <= 1 take the serial path without spawning threads.
        int seen = 0;
        nc_parallel_for(0, 8, [&](int) { ++seen; });
        nc_parallel_for(5, 1, [&](int) { ++seen; });
        if (seen != 5) { std::printf("[FAIL] parallel_for serial path saw %d, want 5\n", seen); ok = false; }
    }
    std::printf("[%s] parallel_for exception safety\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    // Review finding 3: an explicit CLI choice outranks STRATA_MMPROJ_CPU.  load() reads the env only when
    // cpu_explicit is false; with a bad path it fails after the decision, so is_cpu_mode() is checked before
    // the open, and the env is toggled around each case.  A missing GGUF still fails load() either way.
    {
        auto set_env = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        const char* saved_raw = std::getenv("STRATA_MMPROJ_CPU");
        const bool had_saved = (saved_raw != nullptr);
        const std::string saved_copy = had_saved ? std::string(saved_raw) : std::string();
        set_env("STRATA_MMPROJ_CPU", "1");
        std::string e1;
        enc.load("/nonexistent-mmproj.gguf", 0, e1, /*use_cpu=*/false, 1, /*cpu_explicit=*/true);
        if (enc.is_cpu_mode()) { std::printf("[FAIL] explicit gpu must outrank STRATA_MMPROJ_CPU=1\n"); return false; }
        enc.load("/nonexistent-mmproj.gguf", 0, e1, /*use_cpu=*/false, 1, /*cpu_explicit=*/false);
        if (!enc.is_cpu_mode()) { std::printf("[FAIL] env must enable cpu when no explicit choice\n"); return false; }
        set_env("STRATA_MMPROJ_CPU", had_saved ? saved_copy.c_str() : nullptr);
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> rgb(56 * 56 * 3, 128);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    bool pass = (toks == 5 && (int)out.size() == 5 * 3072);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d vision tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim);
    return pass;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 7) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_70)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    const int sm = nc_device_sm_version(0);
    const bool use_bf16 = nc_device_has_bf16_tc(0);
    if (sm < 70) {
        std::printf("[PASS/CHECK] Dense BF16/FP16 Prefill Cache: skipped on sm_%d (< sm_70)\n", sm);
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    const size_t scr_elems = use_bf16 ? ((size_t)N * K) : ((size_t)N * K + (size_t)M * K + (size_t)M * N);
    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    __half* d_f16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, scr_elems * 2);
    if (use_bf16) cudaMalloc(&d_bf16, (size_t)N * K * 2);
    else          cudaMalloc(&d_f16,  (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, scr_elems);
    if (use_bf16) {
        nc_cache_linear_bf16(w, d_bf16, nullptr);
        w.bf16 = d_bf16;
    } else {
        nc_cache_linear_f16(w, d_f16, nullptr);
        w.f16_cache = d_f16;
    }
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr; w.f16_cache = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, scr_elems);
    cudaEventRecord(e1);
    if (use_bf16) w.bf16 = d_bf16; else w.f16_cache = d_f16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, scr_elems);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr);
    if (d_bf16) cudaFree(d_bf16);
    if (d_f16)  cudaFree(d_f16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense %s Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", use_bf16 ? "BF16" : "FP16",
                M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --prefill 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --prefill 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = nc_gdp_wy_workspace_bytes(128, H);
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_gguf = (mode == 1);
        const int T = (mode == 0) ? 96 : 77; // test both exact multiple of 32 and partial tail chunk
        std::mt19937 rng(77700 + mode);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = is_gguf ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, is_gguf, is_gguf);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, is_gguf, is_gguf);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);
        bool pass = ran && o_cos > 0.99999 && s_cos > 0.99999 && o_max < 2e-2 && s_max < 2e-3;
        std::printf("[%s] GDP WY Chunked Prefill (%s, T=%d): out_cos=%.7f max=%.5f | ssm_cos=%.7f max=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", is_gguf ? "GGUF" : "ST", T, o_cos, o_max, s_cos, s_max);
        ok &= pass;

        if (mode == 0) {
            // Timing check on T=256 (standard prefill chunk)
            const int Tb = 256;
            __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
            cudaMalloc(&bq, (size_t)Tb * H * dk * 2);
            cudaMalloc(&bk, (size_t)Tb * H * hh * dk * 2);
            cudaMalloc(&bv, (size_t)Tb * H * hh * dv * 2);
            cudaMalloc(&bdec, (size_t)Tb * H * 2);
            cudaMalloc(&bbet, (size_t)Tb * H * hh * 2);
            cudaMalloc(&bo, (size_t)Tb * H * dv * 2);
            cudaMemset(bq, 0x3C, (size_t)Tb * H * dk * 2);
            cudaMemset(bk, 0x3C, (size_t)Tb * H * hh * dk * 2);
            cudaMemset(bv, 0x3C, (size_t)Tb * H * hh * dv * 2);
            cudaMemset(bdec, 0, (size_t)Tb * H * 2);
            cudaMemset(bbet, 0, (size_t)Tb * H * hh * 2);
            nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int it = 0; it < 5; ++it)
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            cudaEventRecord(e1);
            for (int it = 0; it < 5; ++it)
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0.0f, ms_wy = 0.0f;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_wy,  e1, e2);
            std::printf("[BENCH] GDP Prefill (T=%d, H=%d): seq=%.3fms wy=%.3fms (%.2fx)\n",
                        Tb, H, ms_ref * 0.2f, ms_wy * 0.2f, ms_ref / (ms_wy + 1e-6f));
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 7) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_70)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_q8_kquant_avx1_parity() {
    bool ok = true;
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> bdist(0, 255);

    const int K = 1024;
    const int nb = K >> 5;
    std::vector<float> x(K);
    for (float& v : x) v = fdist(rng);

    // 1) nc_quant_f32_to_q8_1_cpu (AVX1 on Xeon E5 v2 / AVX2 on modern x86) vs scalar reference
    std::vector<NcCpuActQ8_1> q_avx1(nb), q_ref(nb);
    nc_quant_f32_to_q8_1_cpu(x.data(), q_avx1.data(), K);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x.data() + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        if (amax < 1e-30f) {
            q_ref[b].d = 0.0f; q_ref[b].s = 0.0f;
            std::memset(q_ref[b].qs, 0, 32);
        } else {
            const float d = amax / 127.0f;
            const float id = 127.0f / amax;
            int sum_q = 0;
            for (int i = 0; i < 32; ++i) {
                int qi = (int)std::nearbyintf(std::clamp(xb[i] * id, -127.0f, 127.0f));
                q_ref[b].qs[i] = (int8_t)qi;
                sum_q += qi;
            }
            q_ref[b].d = d;
            q_ref[b].s = d * (float)sum_q;
        }
    }
    int q8_mismatch = 0;
    for (int b = 0; b < nb; ++b) {
        if (std::fabs(q_avx1[b].d - q_ref[b].d) > 1e-6f) ++q8_mismatch;
        for (int i = 0; i < 32; ++i) {
            if (std::abs((int)q_avx1[b].qs[i] - (int)q_ref[b].qs[i]) > 1) ++q8_mismatch;
        }
    }
    if (q8_mismatch != 0) ok = false;

    // 2) nc_f32_to_bf16_cpu vs scalar
    std::vector<uint16_t> bf_avx1(K), bf_ref(K);
    nc_f32_to_bf16_cpu(x.data(), bf_avx1.data(), (size_t)K);
    for (int i = 0; i < K; ++i) bf_ref[i] = f32_to_bf16(x[i]);
    int bf_mismatch = 0;
    for (int i = 0; i < K; ++i) if (bf_avx1[i] != bf_ref[i]) ++bf_mismatch;
    if (bf_mismatch != 0) ok = false;

    // 3) Multi-token Q8_0 / Q4_K / Q5_K / Q6_K / Q3_K dispatched SIMD vs exact scalar
    constexpr int MAX_T = 8;
    std::vector<std::vector<NcCpuActQ8_1>> acts(MAX_T, std::vector<NcCpuActQ8_1>(nb));
    const NcCpuActQ8_1* aptrs[MAX_T];
    for (int t = 0; t < MAX_T; ++t) {
        for (float& v : x) v = fdist(rng);
        nc_quant_f32_to_q8_1_cpu(x.data(), acts[t].data(), K);
        aptrs[t] = acts[t].data();
    }

    auto make_fp16 = [](float f) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x3FFu;
        if (exp <= 0) return (uint16_t)sign;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    };

    // Q8_0: 34 B / 32 elems
    std::vector<uint8_t> row_q8((size_t)nb * 34u);
    for (int b = 0; b < nb; ++b) {
        uint16_t dh = make_fp16(0.02f * (float)((b % 7) + 1));
        std::memcpy(row_q8.data() + b * 34, &dh, 2);
        for (int i = 0; i < 32; ++i) row_q8[b * 34 + 2 + i] = (uint8_t)bdist(rng);
    }
    float max_rel_q8 = 0.0f;
    for (int cnt : {1, 4, 8}) {
        float out_a[8] = {}, out_s[8] = {};
        nc_kquant_row_multi_tok_cpu(NcQuantType::Q8_0, row_q8.data(), aptrs, cnt, K, out_a);
        for (int b = 0; b < nb; ++b) {
            uint16_t dh = 0; std::memcpy(&dh, row_q8.data() + b * 34, 2);
            const float dw = nc_dq::fp16_to_f32(dh);
            const int8_t* qw = reinterpret_cast<const int8_t*>(row_q8.data() + b * 34 + 2);
            for (int m = 0; m < cnt; ++m) {
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int)qw[i] * (int)aptrs[m][b].qs[i];
                out_s[m] += (dw * aptrs[m][b].d) * (float)dot;
            }
        }
        for (int m = 0; m < cnt; ++m) {
            float rel = std::fabs(out_a[m] - out_s[m]) / (std::fabs(out_s[m]) + 1e-5f);
            max_rel_q8 = std::max(max_rel_q8, rel);
        }
    }
    if (max_rel_q8 > 1e-5f) ok = false;

    // Q4_K / Q5_K / Q6_K / Q3_K finite & multi-tok vs single-tok consistency
    auto check_kq = [&](NcQuantType qt, size_t sb_bytes, size_t d_off, int dmin_off) {
        const int nsb = K >> 8;
        std::vector<uint8_t> buf((size_t)nsb * sb_bytes);
        for (uint8_t& v : buf) v = (uint8_t)bdist(rng);
        for (int sb = 0; sb < nsb; ++sb) {
            uint16_t dh = make_fp16(0.03f);
            std::memcpy(buf.data() + sb * sb_bytes + d_off, &dh, 2);
            if (dmin_off >= 0) {
                uint16_t dm = make_fp16(0.01f);
                std::memcpy(buf.data() + sb * sb_bytes + (size_t)dmin_off, &dm, 2);
            }
        }
        float out8[8] = {};
        nc_kquant_row_multi_tok_cpu(qt, buf.data(), aptrs, 8, K, out8);
        float max_rel = 0.0f;
        for (int m = 0; m < 8; ++m) {
            float s1 = nc_kquant_dot_q8_1_cpu(qt, buf.data(), aptrs[m], K);
            if (!std::isfinite(out8[m]) || !std::isfinite(s1)) ok = false;
            float rel = std::fabs(out8[m] - s1) / (std::fabs(s1) + 1e-5f);
            max_rel = std::max(max_rel, rel);
        }
        if (max_rel > 1e-5f) ok = false;
        return max_rel;
    };
    float r4 = check_kq(NcQuantType::Q4_K, 144, 0, 2);
    float r5 = check_kq(NcQuantType::Q5_K, 176, 0, 2);
    float r6 = check_kq(NcQuantType::Q6_K, 210, 208, -1);
    float r3 = check_kq(NcQuantType::Q3_K, 110, 108, -1);

    // Quick Q8_0 throughput benchmark: dispatched SIMD vs scalar (cnt=8, 2048 rows x 1024 K)
    auto t0 = std::chrono::steady_clock::now();
    float sink_a = 0.0f;
    for (int r = 0; r < 2048; ++r) {
        float tmp[8];
        nc_kquant_row_multi_tok_cpu(NcQuantType::Q8_0, row_q8.data(), aptrs, 8, K, tmp);
        sink_a += tmp[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    float sink_s = 0.0f;
    for (int r = 0; r < 2048; ++r) {
        float tmp[8] = {};
        for (int b = 0; b < nb; ++b) {
            uint16_t dh = 0; std::memcpy(&dh, row_q8.data() + b * 34, 2);
            const float dw = nc_dq::fp16_to_f32(dh);
            const int8_t* qw = reinterpret_cast<const int8_t*>(row_q8.data() + b * 34 + 2);
            for (int m = 0; m < 8; ++m) {
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int)qw[i] * (int)aptrs[m][b].qs[i];
                tmp[m] += (dw * aptrs[m][b].d) * (float)dot;
            }
        }
        sink_s += tmp[0];
    }
    auto t2 = std::chrono::steady_clock::now();
    const double ms_a = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_s = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("[%s] CPU %s Q8_0/K-quant parity: q8_mis=%d bf_mis=%d rel(q8=%.2e q4k=%.2e q5k=%.2e q6k=%.2e q3k=%.2e) Q8_0_8tok=%.2fms vs scalar=%.2fms (%.2fx) (sink=%.1f/%.1f)\n",
                ok ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), q8_mismatch, bf_mismatch, max_rel_q8, r4, r5, r6, r3,
                ms_a, ms_s, ms_s / std::max(ms_a, 1e-6), sink_a, sink_s);
    return ok;
}

static bool test_q8_0_moe_tc_grouped_parity() {
    int dev = 0, maj = 0, min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj * 10 + min < 70) {
        std::printf("[SKIP] Q8_0 MoE WMMA TC grouped parity: requires sm_70+\n");
        return true;
    }
    const int T = 64, L = 768, I = 4096, n_groups = 2;
    const size_t rb1 = (size_t)(L >> 5) * 34u;
    const size_t rb2 = (size_t)(I >> 5) * 34u;
    const size_t w1_bytes = (size_t)I * rb1;
    const size_t w2_bytes = (size_t)L * rb2;

    std::mt19937 rng(778899);
    std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);
    std::uniform_int_distribution<int> idist(-64, 64);

    auto make_fp16 = [](float f) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x3FFu;
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    };

    std::vector<uint16_t> h_lat((size_t)T * L);
    for (auto& v : h_lat) v = f32_to_bf16(fdist(rng));

    std::vector<uint8_t> h_w1(n_groups * w1_bytes), h_w2(n_groups * w2_bytes);
    const uint16_t d_w = make_fp16(0.01f);
    for (int g = 0; g < n_groups; ++g) {
        for (size_t b = 0; b < (size_t)I * (L >> 5); ++b) {
            uint8_t* p = h_w1.data() + g * w1_bytes + b * 34;
            std::memcpy(p, &d_w, 2);
            for (int k = 0; k < 32; ++k) p[2 + k] = (uint8_t)(int8_t)idist(rng);
        }
        for (size_t b = 0; b < (size_t)L * (I >> 5); ++b) {
            uint8_t* p = h_w2.data() + g * w2_bytes + b * 34;
            std::memcpy(p, &d_w, 2);
            for (int k = 0; k < 32; ++k) p[2 + k] = (uint8_t)(int8_t)idist(rng);
        }
    }

    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_lq8 = nullptr, *d_glq8 = nullptr, *d_iq8 = nullptr;
    float *d_acc_tc = nullptr, *d_acc_dp = nullptr, *d_wts = nullptr;
    int32_t *d_toks = nullptr;
    GpuExpertGroup* d_grps = nullptr;

    const int total_tasks = T;
    cudaMalloc(&d_lat, h_lat.size() * 2);
    cudaMalloc(&d_inter, (size_t)total_tasks * I * 2);
    cudaMalloc(&d_w1, h_w1.size());
    cudaMalloc(&d_w2, h_w2.size());
    cudaMalloc(&d_lq8, (size_t)T * nc_act_img_col_bytes(L));
    cudaMalloc(&d_glq8, (size_t)total_tasks * nc_act_img_col_bytes(L));
    cudaMalloc(&d_iq8, (size_t)total_tasks * nc_act_img_col_bytes(I));
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_acc_dp, (size_t)T * L * 4);
    cudaMalloc(&d_toks, (size_t)total_tasks * 4);
    cudaMalloc(&d_wts, (size_t)total_tasks * 4);
    cudaMalloc(&d_grps, (size_t)n_groups * sizeof(GpuExpertGroup));

    cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice);

    std::vector<int32_t> h_toks(total_tasks);
    std::vector<float> h_wts(total_tasks, 0.5f);
    for (int i = 0; i < total_tasks; ++i) h_toks[i] = i;
    cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);

    GpuExpertGroup h_grps[2] = {};
    for (int g = 0; g < n_groups; ++g) {
        h_grps[g].w1_packed = d_w1 + g * w1_bytes;
        h_grps[g].w2_packed = d_w2 + g * w2_bytes;
        h_grps[g].tok_offset = g * (T / n_groups);
        h_grps[g].count = T / n_groups;
    }
    cudaMemcpy(d_grps, h_grps, sizeof(h_grps), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_dp, 0, (size_t)T * L * 4);

    nc_kquant_experts_gpu_grouped(NcQuantType::Q8_0, NcQuantType::Q8_0, d_lat, T,
                                  d_grps, n_groups, total_tasks, d_toks, d_wts,
                                  d_inter, d_lq8, d_glq8, d_iq8, d_acc_tc, L, I, 16.0f, nullptr, true);
    nc_kquant_experts_gpu_grouped(NcQuantType::Q8_0, NcQuantType::Q8_0, d_lat, T,
                                  d_grps, n_groups, total_tasks, d_toks, d_wts,
                                  d_inter, d_lq8, d_glq8, d_iq8, d_acc_dp, L, I, 16.0f, nullptr, false);
    cudaDeviceSynchronize();

    std::vector<float> out_tc((size_t)T * L), out_dp((size_t)T * L);
    cudaMemcpy(out_tc.data(), d_acc_tc, out_tc.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_dp.data(), d_acc_dp, out_dp.size() * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb_n = 0;
    for (size_t i = 0; i < out_tc.size(); ++i) {
        dot += (double)out_tc[i] * (double)out_dp[i];
        na  += (double)out_tc[i] * (double)out_tc[i];
        nb_n += (double)out_dp[i] * (double)out_dp[i];
    }
    const double cos_s = dot / (std::sqrt(na * nb_n) + 1e-12);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int it = 0; it < 10; ++it) {
        nc_kquant_experts_gpu_grouped(NcQuantType::Q8_0, NcQuantType::Q8_0, d_lat, T,
                                      d_grps, n_groups, total_tasks, d_toks, d_wts,
                                      d_inter, d_lq8, d_glq8, d_iq8, d_acc_tc, L, I, 16.0f, nullptr, true);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_tc = 0.0f; cudaEventElapsedTime(&ms_tc, e0, e1);
    cudaEventRecord(e0);
    for (int it = 0; it < 10; ++it) {
        nc_kquant_experts_gpu_grouped(NcQuantType::Q8_0, NcQuantType::Q8_0, d_lat, T,
                                      d_grps, n_groups, total_tasks, d_toks, d_wts,
                                      d_inter, d_lq8, d_glq8, d_iq8, d_acc_dp, L, I, 16.0f, nullptr, false);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_dp = 0.0f; cudaEventElapsedTime(&ms_dp, e0, e1);

    const bool ok = (cos_s > 0.9995);
    std::printf("[%s] Q8_0 MoE WMMA TC grouped (T=%d, sm_%d%d): cos=%.7f tc=%.3fms dp4a=%.3fms (%.2fx)\n",
                ok ? "PASS/CHECK" : "FAIL", T, maj, min, cos_s, ms_tc / 10.0f, ms_dp / 10.0f,
                ms_dp / std::max(ms_tc, 1e-4f));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_w1); cudaFree(d_w2);
    cudaFree(d_lq8); cudaFree(d_glq8); cudaFree(d_iq8);
    cudaFree(d_acc_tc); cudaFree(d_acc_dp); cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grps);
    return ok;
}

static bool test_kquant_linear_m8_and_fallback() {
    const int N = 256, K = 512, M = 16;
    const size_t rb = (size_t)(K >> 5) * 34u;
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> idist(-64, 64);
    auto make_fp16 = [](float f) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x3FFu;
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    };

    std::vector<uint16_t> h_A((size_t)M * K);
    for (auto& v : h_A) v = f32_to_bf16(fdist(rng));
    std::vector<uint8_t> h_W((size_t)N * rb);
    const uint16_t d_w = make_fp16(0.02f);
    for (size_t b = 0; b < (size_t)N * (K >> 5); ++b) {
        std::memcpy(h_W.data() + b * 34, &d_w, 2);
        for (int k = 0; k < 32; ++k) h_W[b * 34 + 2 + k] = (uint8_t)(int8_t)idist(rng);
    }

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    __nv_bfloat16 *d_A = nullptr, *d_C_ref = nullptr, *d_C_fb = nullptr, *d_C_m8 = nullptr, *d_deq = nullptr;
    uint8_t *d_W = nullptr, *d_act = nullptr;
    const size_t scratch_elems = (size_t)2 * ((size_t)N * K + (size_t)M * (K + N));
    cudaMalloc(&d_A, h_A.size() * 2);
    cudaMalloc(&d_W, h_W.size());
    cudaMalloc(&d_C_ref, (size_t)M * N * 2);
    cudaMalloc(&d_C_fb,  (size_t)M * N * 2);
    cudaMalloc(&d_C_m8,  (size_t)8 * N * 2);
    cudaMalloc(&d_deq, scratch_elems * 2);
    cudaMalloc(&d_act, (size_t)8 * nc_act_img_col_bytes(K));
    cudaMemcpy(d_A, h_A.data(), h_A.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice);

    NcLinearWeight W{};
    W.raw = d_W; W.qtype = NcQuantType::Q8_0; W.N = N; W.K = K;

    // Reference M=16 via cuBLAS dequant
    nc_kquant_linear(cublas, d_A, nullptr, W, d_C_ref, M, d_deq, d_act, nullptr, scratch_elems);
    // Fallback M=16 with deq_scratch=nullptr -> chunked M<=8 GEMV
    nc_kquant_linear(cublas, d_A, nullptr, W, d_C_fb,  M, nullptr, d_act, nullptr, 0);
    // Direct M=8 GEMV
    nc_kquant_linear(cublas, d_A, nullptr, W, d_C_m8,  8, d_deq, d_act, nullptr, scratch_elems);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_ref((size_t)M * N), h_fb((size_t)M * N), h_m8((size_t)8 * N);
    cudaMemcpy(h_ref.data(), d_C_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fb.data(),  d_C_fb,  h_fb.size() * 2,  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_m8.data(),  d_C_m8,  h_m8.size() * 2,  cudaMemcpyDeviceToHost);

    auto cos_vec = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
        double dot = 0, na = 0, nb_n = 0;
        for (size_t i = 0; i < n; ++i) {
            double x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
            dot += x * y; na += x * x; nb_n += y * y;
        }
        return dot / (std::sqrt(na * nb_n) + 1e-12);
    };
    const double cos_fb = cos_vec(h_ref, h_fb, (size_t)M * N);
    const double cos_m8 = cos_vec(h_ref, h_m8, (size_t)8 * N);
    const bool ok = (cos_fb > 0.999 && cos_m8 > 0.999);
    std::printf("[%s] Q8_0 nc_kquant_linear M=8 GEMV & null-scratch fallback: cos_m8=%.7f cos_fb=%.7f\n",
                ok ? "PASS/CHECK" : "FAIL", cos_m8, cos_fb);
    cublasDestroy(cublas);
    cudaFree(d_A); cudaFree(d_W); cudaFree(d_C_ref); cudaFree(d_C_fb); cudaFree(d_C_m8);
    cudaFree(d_deq); cudaFree(d_act);
    return ok;
}

static bool test_gdp_t1_fused_parity() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    std::printf("[SKIP] nc_gdp_t1_fused parity: HIP build\n");
    return true;
#else
    bool ok = true;
    const int H = 4, DK = 128, DV = 64, NHH = 3;
    const int DQ = H * DK, DKC = H * NHH * DK, DVC = H * NHH * DV;
    std::mt19937 rng(654321);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    for (bool gguf_mode : {false, true}) {
        std::vector<uint16_t> hq(DQ), hk(DKC), hv(DVC), hdec(H), hbet(H * NHH), hgate(H * DV), honw(H * DV);
        std::vector<uint16_t> hq_w(DQ * 4), hk_w(DKC * 4), hv_w(DVC * 4);
        std::vector<uint16_t> hq_st(DQ * 3), hk_st(DKC * 3), hv_st(DVC * 3);
        std::vector<float> hA(H), hdt(H), hssm((size_t)H * DV * DK);
        for (auto& v : hq) v = f32_to_bf16(fdist(rng));
        for (auto& v : hk) v = f32_to_bf16(fdist(rng));
        for (auto& v : hv) v = f32_to_bf16(fdist(rng));
        for (auto& v : hdec) v = f32_to_bf16(fdist(rng));
        for (auto& v : hbet) v = f32_to_bf16(fdist(rng));
        for (auto& v : hgate) v = f32_to_bf16(fdist(rng));
        for (auto& v : honw) v = f32_to_bf16(0.5f + std::fabs(fdist(rng)));
        for (auto& v : hq_w) v = f32_to_bf16(fdist(rng));
        for (auto& v : hk_w) v = f32_to_bf16(fdist(rng));
        for (auto& v : hv_w) v = f32_to_bf16(fdist(rng));
        for (auto& v : hq_st) v = f32_to_bf16(fdist(rng));
        for (auto& v : hk_st) v = f32_to_bf16(fdist(rng));
        for (auto& v : hv_st) v = f32_to_bf16(fdist(rng));
        for (int h = 0; h < H; ++h) {
            float alog = -1.0f + 0.5f * fdist(rng);
            hA[h] = gguf_mode ? -std::exp(alog) : alog;
            hdt[h] = fdist(rng);
        }
        for (auto& v : hssm) v = 0.1f * fdist(rng);

        __nv_bfloat16 *dq, *dk, *dv, *ddec, *dbet, *dgate, *donw, *dqw, *dkw, *dvw;
        __nv_bfloat16 *dqs1, *dks1, *dvs1, *dqs2, *dks2, *dvs2, *dqc, *dkc, *dvc, *do_tmp, *dout1, *dout2;
        float *dA, *ddt, *dssm1, *dssm2;
        cudaMalloc(&dq, hq.size()*2); cudaMalloc(&dk, hk.size()*2); cudaMalloc(&dv, hv.size()*2);
        cudaMalloc(&ddec, hdec.size()*2); cudaMalloc(&dbet, hbet.size()*2);
        cudaMalloc(&dgate, hgate.size()*2); cudaMalloc(&donw, honw.size()*2);
        cudaMalloc(&dqw, hq_w.size()*2); cudaMalloc(&dkw, hk_w.size()*2); cudaMalloc(&dvw, hv_w.size()*2);
        cudaMalloc(&dqs1, hq_st.size()*2); cudaMalloc(&dks1, hk_st.size()*2); cudaMalloc(&dvs1, hv_st.size()*2);
        cudaMalloc(&dqs2, hq_st.size()*2); cudaMalloc(&dks2, hk_st.size()*2); cudaMalloc(&dvs2, hv_st.size()*2);
        cudaMalloc(&dqc, hq.size()*2); cudaMalloc(&dkc, hk.size()*2); cudaMalloc(&dvc, hv.size()*2);
        cudaMalloc(&do_tmp, hgate.size()*2); cudaMalloc(&dout1, hgate.size()*2); cudaMalloc(&dout2, hgate.size()*2);
        cudaMalloc(&dA, hA.size()*4); cudaMalloc(&ddt, hdt.size()*4);
        cudaMalloc(&dssm1, hssm.size()*4); cudaMalloc(&dssm2, hssm.size()*4);

        cudaMemcpy(dq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dgate, hgate.data(), hgate.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(donw, honw.data(), honw.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqw, hq_w.data(), hq_w.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkw, hk_w.data(), hk_w.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvw, hv_w.data(), hv_w.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqs1, hq_st.data(), hq_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dks1, hk_st.data(), hk_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvs1, hv_st.data(), hv_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dqs2, hq_st.data(), hq_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dks2, hk_st.data(), hk_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvs2, hv_st.data(), hv_st.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), hA.size()*4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), hdt.size()*4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm1, hssm.data(), hssm.size()*4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm2, hssm.data(), hssm.size()*4, cudaMemcpyHostToDevice);

        // Unfused reference
        nc_gdp_conv1d_silu_qkv(dq, dqc, dqs1, dqw, DQ, dk, dkc, dks1, dkw, DKC, dv, dvc, dvs1, dvw, DVC, 1, nullptr);
        nc_gdp_recurrence(dqc, dkc, dvc, ddec, dbet, dA, ddt, dssm1, do_tmp, 1, H, DK, DV, NHH, -10.0f, nullptr, nullptr, gguf_mode, gguf_mode);
        nc_gdp_o_norm_gated(do_tmp, dgate, donw, dout1, 1, H, DV, 1e-5f, nullptr);

        // Fused T=1
        nc_gdp_t1_fused(dq, dqs2, dqw, dk, dks2, dkw, dv, dvs2, dvw, ddec, dbet, dA, ddt, dssm2, dgate, donw, dout2,
                        H, -10.0f, 1e-5f, nullptr, gguf_mode, gguf_mode);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o1(H * DV), o2(H * DV);
        std::vector<float> s1(hssm.size()), s2(hssm.size());
        cudaMemcpy(o1.data(), dout1, o1.size()*2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), dout2, o2.size()*2, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), dssm1, s1.size()*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s2.data(), dssm2, s2.size()*4, cudaMemcpyDeviceToHost);

        float max_o = 0.0f, max_s = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) max_o = std::max(max_o, std::fabs(bf16_to_f32(o1[i]) - bf16_to_f32(o2[i])));
        for (size_t i = 0; i < s1.size(); ++i) max_s = std::max(max_s, std::fabs(s1[i] - s2[i]));
        if (max_o > 1e-2f || max_s > 1e-4f) ok = false;
        std::printf("[%s] nc_gdp_t1_fused parity (gguf=%d): max_out_err=%.2e max_ssm_err=%.2e\n",
                    (max_o <= 1e-2f && max_s <= 1e-4f) ? "PASS/CHECK" : "FAIL", (int)gguf_mode, max_o, max_s);

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbet);
        cudaFree(dgate); cudaFree(donw); cudaFree(dqw); cudaFree(dkw); cudaFree(dvw);
        cudaFree(dqs1); cudaFree(dks1); cudaFree(dvs1); cudaFree(dqs2); cudaFree(dks2); cudaFree(dvs2);
        cudaFree(dqc); cudaFree(dkc); cudaFree(dvc); cudaFree(do_tmp); cudaFree(dout1); cudaFree(dout2);
        cudaFree(dA); cudaFree(ddt); cudaFree(dssm1); cudaFree(dssm2);
    }
    return ok;
#endif
}

static bool test_prefill_borrow_planner() {
    bool ok = true;
    int chunk = 0, auto_max = 0;
    bool borrow = false;

    // 1) CLI parser: auto, auto:32768, fixed integer, invalid values
    if (!nc_parse_prefill_arg("auto", chunk, borrow, auto_max) || !borrow || auto_max < 512) ok = false;
    if (!nc_parse_prefill_arg("auto:32768", chunk, borrow, auto_max) || !borrow || auto_max != 32768) ok = false;
    if (!nc_parse_prefill_arg("AUTO:16384", chunk, borrow, auto_max) || !borrow || auto_max != 16384) ok = false;
    if (!nc_parse_prefill_arg("2048", chunk, borrow, auto_max) || borrow || auto_max != 0 || chunk != 2048) ok = false;
    if (nc_parse_prefill_arg("auto:", chunk, borrow, auto_max)) ok = false;
    if (nc_parse_prefill_arg("auto:100", chunk, borrow, auto_max)) ok = false;
    if (nc_parse_prefill_arg("auto:abc", chunk, borrow, auto_max)) ok = false;
    if (nc_parse_prefill_arg("-1", chunk, borrow, auto_max)) ok = false;

    // 2) Chunk planner: short prompt stays at decode_tmax; long prompt picks exact or largest 256-aligned chunk
    auto bytes_fn = [](int T) -> size_t { return (size_t)T * 65536u; };  // 64 KiB/tok
    if (nc_plan_prefill_borrow_chunk(200, 256, 32768, 4ULL << 30, bytes_fn) != 256) ok = false;
    if (nc_plan_prefill_borrow_chunk(1000, 256, 32768, 4ULL << 30, bytes_fn) != 1000) ok = false;
    if (nc_plan_prefill_borrow_chunk(40000, 256, 32768, 4ULL << 30, bytes_fn) != 32768) ok = false;
    // Budget fits 4096 tokens (256 MiB) but not 4352
    if (nc_plan_prefill_borrow_chunk(32768, 256, 32768, 4096ULL * 65536u, bytes_fn) != 4096) ok = false;
    // Budget too small even for 512 -> stays at decode_tmax
    if (nc_plan_prefill_borrow_chunk(32768, 256, 32768, 300ULL * 65536u, bytes_fn) != 256) ok = false;

    // 3) Live GPU tail-borrow + scratch write + host refill byte-exact parity
    const size_t slot_b = 4096;
    const int n_slots = 64;
    const int keep_slots = 16;
    const size_t pool_b = (size_t)n_slots * slot_b;
    std::vector<uint8_t> h_orig(pool_b), h_check(pool_b);
    for (size_t i = 0; i < pool_b; ++i) h_orig[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    uint8_t* d_pool = nullptr;
    if (cudaMalloc(&d_pool, pool_b) == cudaSuccess) {
        cudaMemcpy(d_pool, h_orig.data(), pool_b, cudaMemcpyHostToDevice);
        // Borrow tail [keep_slots * slot_b, pool_b) and overwrite with scratch pattern
        const size_t borrow_off = (size_t)keep_slots * slot_b;
        const size_t borrow_len = pool_b - borrow_off;
        cudaMemset(d_pool + borrow_off, 0xA5, borrow_len);
        // Verify kept hot prefix is untouched
        cudaMemcpy(h_check.data(), d_pool, borrow_off, cudaMemcpyDeviceToHost);
        if (std::memcmp(h_check.data(), h_orig.data(), borrow_off) != 0) ok = false;
        // Refill evicted tail from host arena
        cudaMemcpy(d_pool + borrow_off, h_orig.data() + borrow_off, borrow_len, cudaMemcpyHostToDevice);
        cudaMemcpy(h_check.data(), d_pool, pool_b, cudaMemcpyDeviceToHost);
        if (std::memcmp(h_check.data(), h_orig.data(), pool_b) != 0) ok = false;
        cudaFree(d_pool);
    }

    std::printf("[%s] Prefill expert-cache borrow planner & GPU tail refill: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "MISMATCH");
    return ok;
}

static bool test_global_expert_pool_planner() {
    bool ok = true;
    const int L = 4, E = 16;
    const std::vector<size_t> eb(L, 1024);
    const size_t avail = 24 * 1024;  // room for 24 slots total (avg 6/layer)

    // 1) No eprof: uniform slots, slot-major interleaved so tail eviction is balanced across all layers
    std::vector<const uint64_t*> no_ep(L, nullptr);
    std::vector<int> slots;
    std::vector<std::vector<size_t>> offs;
    size_t tot = nc_plan_global_expert_pool(L, E, eb, avail, no_ep, {}, slots, offs);
    if (tot != avail) ok = false;
    for (int i = 0; i < L; ++i) {
        if (slots[(size_t)i] != 6 || (int)offs[(size_t)i].size() != 6) ok = false;
        for (int r = 1; r < (int)offs[(size_t)i].size(); ++r) {
            if (offs[(size_t)i][(size_t)r] <= offs[(size_t)i][(size_t)(r - 1)]) ok = false;
        }
    }
    // Tail 25% borrow (limit = 18 * 1024): every layer keeps >= 4 slots (none drops to 0!)
    for (int i = 0; i < L; ++i) {
        int kept = 0;
        for (size_t o : offs[(size_t)i]) if (o + 1024 <= 18 * 1024) ++kept;
        if (kept < 4) ok = false;
    }

    // 2) Skewed eprof: layer 0 is 10x hotter than layer 3 -> layer 0 gets more slots, and offsets stay ascending
    std::vector<std::vector<uint64_t>> ep_data(L, std::vector<uint64_t>(E, 1));
    for (int e = 0; e < 12; ++e) ep_data[0][(size_t)e] = 1000 - e * 10;
    for (int e = 0; e < 4; ++e)  ep_data[3][(size_t)e] = 50 - e * 5;
    std::vector<const uint64_t*> ep_ptrs = {ep_data[0].data(), ep_data[1].data(), ep_data[2].data(), ep_data[3].data()};
    tot = nc_plan_global_expert_pool(L, E, eb, avail, ep_ptrs, {}, slots, offs);
    if (tot != avail) ok = false;
    if (!(slots[0] > slots[3] && slots[3] >= 1)) ok = false;
    for (int i = 0; i < L; ++i) {
        for (int r = 1; r < (int)offs[(size_t)i].size(); ++r) {
            if (offs[(size_t)i][(size_t)r] <= offs[(size_t)i][(size_t)(r - 1)]) ok = false;
        }
    }

    // 3. Mixed-format safetensors + eprof + elastic shrink/remap regression exercising real nc_sync_elastic_layer_slots()
    {
        const int ML = 3, ME = 8;
        std::vector<size_t> meb(ML, 256u);
        std::vector<uint64_t> hot0 = {1000, 900, 800, 700, 600, 500, 400, 300};
        std::vector<uint64_t> cold(ME, 1);
        std::vector<const uint64_t*> mep = {hot0.data(), cold.data(), cold.data()};
        std::vector<int> mslots;
        std::vector<std::vector<size_t>> moffs;
        nc_plan_global_expert_pool(ML, ME, meb, 1536u, mep, {}, mslots, moffs);
        if (mslots[0] != 4 || mslots[1] != 1 || mslots[2] != 1) ok = false;

        // Deliberately pass unclamped slot_ptrs (size 4) and max_slots=4 against mxfp4_count=3 mapping vectors
        std::vector<uint8_t> fake_pool(1536u, 0);
        std::vector<uint8_t*> slot_ptrs(moffs[0].size());
        for (size_t s = 0; s < moffs[0].size(); ++s) slot_ptrs[s] = fake_pool.data() + moffs[0][s];
        const int mxfp4_count = 3;
        int vram_slots = mxfp4_count;
        std::vector<int> slot_to_exp(mxfp4_count, -1);
        std::vector<int> exp_to_slot(ME, -1);
        std::vector<uint64_t> slot_last_use(mxfp4_count, 100);
        for (int s = 0; s < mxfp4_count; ++s) { slot_to_exp[s] = s; exp_to_slot[s] = s; }

        // (a) Full mapped_b=1536 must clamp to 3 (not 4!)
        int n1 = nc_sync_elastic_layer_slots(vram_slots, mslots[0], slot_ptrs, fake_pool.data(), 0u, 256u, 1536u,
                                             slot_to_exp, exp_to_slot, slot_last_use);
        if (n1 != 3 || vram_slots != 3) ok = false;

        // (b) Shrink below slot 2's offset -> evicts slot 2 cleanly
        int n2 = nc_sync_elastic_layer_slots(vram_slots, mslots[0], slot_ptrs, fake_pool.data(), 0u, 256u, moffs[0][2],
                                             slot_to_exp, exp_to_slot, slot_last_use);
        if (n2 != 2 || vram_slots != 2 || slot_to_exp[2] != -1 || exp_to_slot[2] != -1 || slot_last_use[2] != 0) ok = false;

        // (c) Remap back to full 1536 -> grows back to 3 (clamped!), and newly remapped slot 2 stays empty (-1)
        slot_to_exp[2] = 5;  // stale entry to prove grow branch explicitly clears it
        exp_to_slot[5] = 2;
        slot_last_use[2] = 999;
        int n3 = nc_sync_elastic_layer_slots(vram_slots, mslots[0], slot_ptrs, fake_pool.data(), 0u, 256u, 1536u,
                                             slot_to_exp, exp_to_slot, slot_last_use);
        if (n3 != 3 || vram_slots != 3 || slot_to_exp[2] != -1 || exp_to_slot[5] != -1 || slot_last_use[2] != 0) ok = false;
    }

    std::printf("[%s] Global shared expert pool planner & balanced tail borrow: %s (skew slots=%d,%d,%d,%d)\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "MISMATCH",
                slots[0], slots[1], slots[2], slots[3]);
    return ok;
}

static bool test_kquant_moe_tc_grouped_parity() {
    int dev = 0, maj = 0, min = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj * 10 + min < 70) {
        std::printf("[SKIP] K-quant MoE WMMA TC grouped parity: requires sm_70+\n");
        return true;
    }

    auto make_fp16 = [](float f) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x3FFu;
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    };

    auto sb_bytes = [](NcQuantType qt) -> size_t {
        switch (qt) {
            case NcQuantType::Q4_K: return 144u;
            case NcQuantType::Q5_K: return 176u;
            case NcQuantType::Q6_K: return 210u;
            case NcQuantType::Q3_K: return 110u;
            case NcQuantType::Q2_K: return 84u;
            default: return 0u;
        }
    };

    auto fill_kquant_buf = [&](std::vector<uint8_t>& buf, NcQuantType qt, int rows, int cols, std::mt19937& rng) {
        const uint16_t d_f16 = make_fp16(0.015f);
        const uint16_t dmin_f16 = make_fp16(0.007f);
        if (qt == NcQuantType::Q8_0) {
            const size_t nb = (size_t)rows * (size_t)(cols >> 5);
            buf.resize(nb * 34u);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + b * 34u;
                std::memcpy(p, &d_f16, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t)(int8_t)((int)(rng() % 121) - 60);
            }
            return;
        }
        const size_t sbb = sb_bytes(qt);
        const size_t nsb = (size_t)rows * (size_t)(cols >> 8);
        buf.resize(nsb * sbb);
        for (size_t sb = 0; sb < nsb; ++sb) {
            uint8_t* p = buf.data() + sb * sbb;
            for (size_t i = 0; i < sbb; ++i) p[i] = (uint8_t)(rng() & 0xFFu);
            if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
                std::memcpy(p + 0, &d_f16, 2);
                std::memcpy(p + 2, &dmin_f16, 2);
            } else if (qt == NcQuantType::Q6_K) {
                std::memcpy(p + 208, &d_f16, 2);
                for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t)(int8_t)((int)(rng() % 31) - 15);
            } else if (qt == NcQuantType::Q3_K) {
                std::memcpy(p + 108, &d_f16, 2);
            } else if (qt == NcQuantType::Q2_K) {
                std::memcpy(p + 80, &d_f16, 2);
                std::memcpy(p + 82, &dmin_f16, 2);
            }
        }
    };

    struct Case { const char* name; NcQuantType w1; NcQuantType w2; };
    const Case cases[] = {
        {"Q8_0", NcQuantType::Q8_0, NcQuantType::Q8_0},
        {"Q4_K", NcQuantType::Q4_K, NcQuantType::Q4_K},
        {"Q5_K", NcQuantType::Q5_K, NcQuantType::Q5_K},
        {"Q6_K", NcQuantType::Q6_K, NcQuantType::Q6_K},
        {"Q3_K", NcQuantType::Q3_K, NcQuantType::Q3_K},
        {"Q2_K", NcQuantType::Q2_K, NcQuantType::Q2_K},
        {"Q4_K+Q6_K", NcQuantType::Q4_K, NcQuantType::Q6_K},
    };

    // 4 groups with tail counts {0, 1, 15, 17} -> total T = 33 (covers empty, single, <16, >16 non-multiple)
    const int grp_counts[4] = {0, 1, 15, 17};
    const int n_grps = 4;
    const int T = 33, L = 768, I = 1024;
    std::mt19937 rng(202604);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<uint16_t> h_lat((size_t)T * L);
    for (auto& v : h_lat) v = f32_to_bf16(fdist(rng));

    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    uint8_t *d_lq8 = nullptr, *d_glq8 = nullptr, *d_iq8 = nullptr;
    float *d_acc_tc = nullptr, *d_acc_dp = nullptr, *d_wts = nullptr;
    int32_t *d_toks = nullptr;
    GpuExpertGroup* d_grps = nullptr;

    cudaMalloc(&d_lat, h_lat.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_lq8, (size_t)T * nc_act_img_col_bytes(L));
    cudaMalloc(&d_glq8, (size_t)T * nc_act_img_col_bytes(L));
    cudaMalloc(&d_iq8, (size_t)T * nc_act_img_col_bytes(I));
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_acc_dp, (size_t)T * L * 4);
    cudaMalloc(&d_toks, (size_t)T * 4);
    cudaMalloc(&d_wts, (size_t)T * 4);
    cudaMalloc(&d_grps, (size_t)n_grps * sizeof(GpuExpertGroup));
    cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);

    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int i = 0; i < T; ++i) h_toks[i] = i;
    cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);

    bool all_ok = true;
    for (const auto& c : cases) {
        std::vector<uint8_t> h_w1, h_w2;
        fill_kquant_buf(h_w1, c.w1, n_grps * I, L, rng);
        fill_kquant_buf(h_w2, c.w2, n_grps * L, I, rng);
        const size_t w1_e = h_w1.size() / (size_t)n_grps;
        const size_t w2_e = h_w2.size() / (size_t)n_grps;

        uint8_t *d_w1 = nullptr, *d_w2 = nullptr;
        cudaMalloc(&d_w1, h_w1.size());
        cudaMalloc(&d_w2, h_w2.size());
        cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice);

        GpuExpertGroup h_grps[4] = {};
        int off = 0;
        for (int g = 0; g < n_grps; ++g) {
            h_grps[g].w1_packed = d_w1 + g * w1_e;
            h_grps[g].w2_packed = d_w2 + g * w2_e;
            h_grps[g].tok_offset = off;
            h_grps[g].count = grp_counts[g];
            off += grp_counts[g];
        }
        cudaMemcpy(d_grps, h_grps, sizeof(h_grps), cudaMemcpyHostToDevice);

        cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
        cudaMemset(d_acc_dp, 0, (size_t)T * L * 4);
        nc_kquant_experts_gpu_grouped(c.w1, c.w2, d_lat, T, d_grps, n_grps, T, d_toks, d_wts,
                                      d_inter, d_lq8, d_glq8, d_iq8, d_acc_tc, L, I, 16.0f, nullptr, true);
        nc_kquant_experts_gpu_grouped(c.w1, c.w2, d_lat, T, d_grps, n_grps, T, d_toks, d_wts,
                                      d_inter, d_lq8, d_glq8, d_iq8, d_acc_dp, L, I, 16.0f, nullptr, false);
        cudaDeviceSynchronize();

        std::vector<float> out_tc((size_t)T * L), out_dp((size_t)T * L);
        cudaMemcpy(out_tc.data(), d_acc_tc, out_tc.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(out_dp.data(), d_acc_dp, out_dp.size() * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < out_tc.size(); ++i) {
            double a = out_tc[i], b = out_dp[i];
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        bool ok = std::isfinite(cos_sim) && cos_sim > 0.9990;
        if (!ok) all_ok = false;
        std::printf("[%s] K-quant MoE WMMA TC grouped parity (%s, T=%d, L=%d, I=%d): cos=%.7f\n",
                    ok ? "PASS/CHECK" : "FAIL", c.name, T, L, I, cos_sim);

        cudaFree(d_w1);
        cudaFree(d_w2);
    }

    cudaFree(d_lat); cudaFree(d_inter);
    cudaFree(d_lq8); cudaFree(d_glq8); cudaFree(d_iq8);
    cudaFree(d_acc_tc); cudaFree(d_acc_dp);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grps);
    return all_ok;
}

static bool test_dsa_cuda_graph_device_pos() {
    const int n_heads = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, topk = 64;
    const int max_ctx = 1024, T = 1;
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    std::vector<uint16_t> h_k((size_t)max_ctx * head_dim), h_v((size_t)max_ctx * head_dim);
    std::vector<uint16_t> h_ik((size_t)max_ctx * idx_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim), h_iq((size_t)idx_heads * idx_dim), h_iw(idx_heads);
    for (auto& x : h_k) x = f32_to_bf16(fdist(rng));
    for (auto& x : h_v) x = f32_to_bf16(fdist(rng));
    for (auto& x : h_ik) x = f32_to_bf16(fdist(rng));
    for (auto& x : h_q) x = f32_to_bf16(fdist(rng));
    for (auto& x : h_iq) x = f32_to_bf16(fdist(rng));
    for (auto& x : h_iw) x = f32_to_bf16(0.5f + 0.5f * std::abs(fdist(rng)));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    __nv_bfloat16 *d_kc = nullptr, *d_vc = nullptr, *d_ikc = nullptr;
    __nv_bfloat16 *d_k1 = nullptr, *d_v1 = nullptr, *d_ik1 = nullptr;
    __nv_bfloat16 *d_q = nullptr, *d_iq = nullptr, *d_iw = nullptr;
    __nv_bfloat16 *d_out_g = nullptr, *d_out_e = nullptr;
    float *d_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    int32_t *d_topk = nullptr, *d_pos = nullptr;
    cudaMalloc(&d_kc, (size_t)max_ctx * head_dim * 2);
    cudaMalloc(&d_vc, (size_t)max_ctx * head_dim * 2);
    cudaMalloc(&d_ikc, (size_t)max_ctx * idx_dim * 2);
    cudaMalloc(&d_k1, (size_t)head_dim * 2);
    cudaMalloc(&d_v1, (size_t)head_dim * 2);
    cudaMalloc(&d_ik1, (size_t)idx_dim * 2);
    cudaMalloc(&d_q, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_iq, (size_t)idx_heads * idx_dim * 2);
    cudaMalloc(&d_iw, (size_t)idx_heads * 2);
    cudaMalloc(&d_out_g, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_out_e, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_scores, (size_t)max_ctx * sizeof(float));
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));
    cudaMalloc(&d_topk, (size_t)topk * sizeof(int32_t));
    cudaMalloc(&d_pos, sizeof(int32_t));

    cudaMemcpy(d_kc, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vc, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ikc, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice);

    // Capture one CUDA graph for sparse DSA step with device-side d_pos and kv_bucket_cap=1024
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    nc_kv_cache_append(d_k1, d_v1, d_kc, d_vc, 0, T, head_dim, stream, NcKvType::BF16, d_pos);
    nc_idx_k_cache_append(d_ik1, d_ikc, 0, T, idx_dim, stream, d_pos);
    nc_dsa_indexer_topk(d_iq, d_iw, d_ikc, d_scores, d_topk, 0, T, idx_heads, idx_dim, topk,
                        stream, nullptr, false, false, d_pos, max_ctx);
    nc_mqa_attention(d_q, d_kc, d_vc, d_topk, topk, d_out_g, d_split_o, d_split_ml,
                     0, T, n_heads, head_dim, stream, nullptr, NcKvType::BF16, false, d_pos);
    cudaError_t ce = cudaStreamEndCapture(stream, &graph);
    bool ok = (ce == cudaSuccess && graph != nullptr);
    if (ok) ok = (cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr);
    if (graph) cudaGraphDestroy(graph);

    // Replay the SAME captured graph at 3 different positions without re-capturing
    const int test_positions[3] = {100, 257, 513};
    double min_cos = 1.0;
    for (int pi = 0; ok && pi < 3; ++pi) {
        const int pos = test_positions[pi];
        cudaMemcpyAsync(d_k1, h_k.data() + (size_t)pos * head_dim, (size_t)head_dim * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_v1, h_v.data() + (size_t)pos * head_dim, (size_t)head_dim * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ik1, h_ik.data() + (size_t)pos * idx_dim, (size_t)idx_dim * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) { ok = false; break; }

        // Eager reference at the same position
        nc_kv_cache_append(d_k1, d_v1, d_kc, d_vc, pos, T, head_dim, stream, NcKvType::BF16);
        nc_idx_k_cache_append(d_ik1, d_ikc, pos, T, idx_dim, stream);
        nc_dsa_indexer_topk(d_iq, d_iw, d_ikc, d_scores, d_topk, pos, T, idx_heads, idx_dim, topk, stream);
        nc_mqa_attention(d_q, d_kc, d_vc, d_topk, topk, d_out_e, d_split_o, d_split_ml,
                         pos, T, n_heads, head_dim, stream);
        cudaStreamSynchronize(stream);

        std::vector<uint16_t> og((size_t)n_heads * head_dim), oe((size_t)n_heads * head_dim);
        cudaMemcpy(og.data(), d_out_g, og.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(oe.data(), d_out_e, oe.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < og.size(); ++i) {
            float a = bf16_to_f32(og[i]), b = bf16_to_f32(oe[i]);
            dot += (double)a * b; na += (double)a * a; nb += (double)b * b;
        }
        double cs = dot / (std::sqrt(na * nb) + 1e-12);
        min_cos = std::min(min_cos, cs);
        if (!(std::isfinite(cs) && cs > 0.99999)) ok = false;
    }

    // Also verify multi-block hist11/emit11/finish11 path (>8192) inside a CUDA graph, including eff_kv <= topk (P2-5)
    {
        const int big_ctx = 10240;
        std::vector<uint16_t> h_ik_big((size_t)big_ctx * idx_dim);
        for (auto& x : h_ik_big) x = f32_to_bf16(fdist(rng));
        __nv_bfloat16* d_ik_big = nullptr;
        float* d_sc_big = nullptr;
        uint32_t* d_tscr = nullptr;
        int32_t* d_tk_big = nullptr;
        cudaMalloc(&d_ik_big, h_ik_big.size() * 2);
        cudaMalloc(&d_sc_big, (size_t)big_ctx * sizeof(float));
        cudaMalloc(&d_tscr, (2052u + (size_t)big_ctx) * sizeof(uint32_t));
        cudaMalloc(&d_tk_big, (size_t)topk * sizeof(int32_t));
        cudaMemcpy(d_ik_big, h_ik_big.data(), h_ik_big.size() * 2, cudaMemcpyHostToDevice);

        cudaGraph_t g2 = nullptr;
        cudaGraphExec_t e2 = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        nc_dsa_indexer_topk(d_iq, d_iw, d_ik_big, d_sc_big, d_tk_big, 0, 1, idx_heads, idx_dim, topk,
                            stream, d_tscr, false, false, d_pos, big_ctx);
        if (cudaStreamEndCapture(stream, &g2) != cudaSuccess || !g2 ||
            cudaGraphInstantiateWithFlags(&e2, g2, 0) != cudaSuccess || !e2) {
            ok = false;
        }
        if (g2) cudaGraphDestroy(g2);

        if (ok) {
            // Replay at pos=29 (eff_kv=30 <= topk=64 -> tail [30..63] must be -1)
            const int p_small = 29;
            cudaMemsetAsync(d_tk_big, 0x55, (size_t)topk * sizeof(int32_t), stream);
            cudaMemcpyAsync(d_pos, &p_small, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(e2, stream);
            cudaStreamSynchronize(stream);
            std::vector<int32_t> tk_s(topk);
            cudaMemcpy(tk_s.data(), d_tk_big, tk_s.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < topk; ++i) {
                const int want = (i < p_small + 1) ? i : -1;
                if (tk_s[(size_t)i] != want) ok = false;
            }
            // Replay at pos=9000 (> 8192 -> valid unique indices in [0..9000])
            const int p_big = 9000;
            cudaMemcpyAsync(d_pos, &p_big, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(e2, stream);
            cudaStreamSynchronize(stream);
            std::vector<int32_t> tk_b(topk);
            cudaMemcpy(tk_b.data(), d_tk_big, tk_b.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < topk; ++i) {
                if (tk_b[(size_t)i] < 0 || tk_b[(size_t)i] > p_big) ok = false;
            }
        }
        if (e2) cudaGraphExecDestroy(e2);
        cudaFree(d_ik_big); cudaFree(d_sc_big); cudaFree(d_tscr); cudaFree(d_tk_big);
    }

    if (exec) cudaGraphExecDestroy(exec);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ikc);
    cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_ik1);
    cudaFree(d_q); cudaFree(d_iq); cudaFree(d_iw);
    cudaFree(d_out_g); cudaFree(d_out_e);
    cudaFree(d_scores); cudaFree(d_split_o); cudaFree(d_split_ml);
    cudaFree(d_topk); cudaFree(d_pos);
    cudaStreamDestroy(stream);

    std::printf("[%s] DSA CUDA Graph with device-side pos_start (3 replays, no recapture): min_cos=%.7f\n",
                ok ? "PASS/CHECK" : "FAIL", min_cos);
    return ok;
}

static bool test_milestone4_fused_and_qil() {
    std::mt19937 rng(440044);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    bool ok = true;

    // 1. Fused wide_write_read_rmsnorm (use_wstep) vs unfused wide_write + wide_read_rmsnorm (bit-exact)
    {
        const int T = 4, H = 3072, R = 3;
        std::vector<float> h_st((size_t)T * R * H), h_wp(R), h_rp(R), h_rd(R);
        std::vector<uint16_t> h_upd((size_t)T * H), h_ext((size_t)T * H), h_nw(H);
        for (auto& x : h_st) x = fdist(rng);
        for (int r = 0; r < R; ++r) { h_wp[r] = 0.7f + 0.1f * r; h_rp[r] = 0.85f - 0.05f * r; h_rd[r] = 0.4f + 0.2f * r; }
        for (auto& x : h_upd) x = f32_to_bf16(fdist(rng));
        for (auto& x : h_ext) x = f32_to_bf16(fdist(rng));
        for (auto& x : h_nw)  x = f32_to_bf16(0.5f + 0.5f * std::abs(fdist(rng)));

        float *d_st1, *d_st2, *d_wp, *d_rp, *d_rd;
        __nv_bfloat16 *d_upd, *d_ext, *d_nw, *d_o1, *d_o2;
        uint8_t *d_q1, *d_q2;
        const size_t qbytes = (size_t)T * nc_act_img_col_bytes(H);
        cudaMalloc(&d_st1, h_st.size() * 4); cudaMalloc(&d_st2, h_st.size() * 4);
        cudaMalloc(&d_wp, R * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_rd, R * 4);
        cudaMalloc(&d_upd, h_upd.size() * 2); cudaMalloc(&d_ext, h_ext.size() * 2); cudaMalloc(&d_nw, h_nw.size() * 2);
        cudaMalloc(&d_o1, h_upd.size() * 2); cudaMalloc(&d_o2, h_upd.size() * 2);
        cudaMalloc(&d_q1, qbytes); cudaMalloc(&d_q2, qbytes);

        cudaMemcpy(d_st1, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st2, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wp, h_wp.data(), R * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rd, h_rd.data(), R * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice);

        nc_wide_write(d_st1, d_upd, d_ext, d_wp, d_rp, 0.5f, T, H, R, nullptr, false);
        nc_wide_read_rmsnorm(d_st1, d_rd, d_nw, d_o1, T, H, R, 1e-5f, nullptr, false, d_q1);
        nc_wide_write_read_rmsnorm(d_st2, d_upd, d_ext, d_wp, d_rp, 0.5f, d_rd, d_nw, d_o2, T, H, R, 1e-5f, nullptr, false, d_q2);
        cudaDeviceSynchronize();

        std::vector<float> s1(h_st.size()), s2(h_st.size());
        std::vector<uint16_t> o1(h_upd.size()), o2(h_upd.size());
        std::vector<uint8_t> q1(qbytes), q2(qbytes);
        cudaMemcpy(s1.data(), d_st1, s1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s2.data(), d_st2, s2.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), d_o1, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), d_o2, o2.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q1.data(), d_q1, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(q2.data(), d_q2, qbytes, cudaMemcpyDeviceToHost);

        int diff_s = 0, diff_o = 0, diff_q = 0;
        for (size_t i = 0; i < s1.size(); ++i) if (s1[i] != s2[i]) diff_s++;
        for (size_t i = 0; i < o1.size(); ++i) if (o1[i] != o2[i]) diff_o++;
        for (size_t i = 0; i < q1.size(); ++i) if (q1[i] != q2[i]) diff_q++;
        if (diff_s != 0 || diff_o != 0 || diff_q != 0) ok = false;
        std::printf("[%s] Fused use_wstep (T=%d, H=%d, R=%d): diff_st=%d diff_out=%d diff_q8=%d\n",
                    (diff_s == 0 && diff_o == 0 && diff_q == 0) ? "PASS/CHECK" : "FAIL", T, H, R, diff_s, diff_o, diff_q);

        cudaFree(d_st1); cudaFree(d_st2); cudaFree(d_wp); cudaFree(d_rp); cudaFree(d_rd);
        cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_nw); cudaFree(d_o1); cudaFree(d_o2);
        cudaFree(d_q1); cudaFree(d_q2);
    }

    // 2. Fused nc_route_down_fused & nc_rmsnorm_f32_up_fused vs unfused
    {
        const int H = 3072, R = 3, NG = 128, ND = 768;
        std::vector<float> h_st(R * H), h_rd(R), h_lat_f32(ND);
        std::vector<uint16_t> h_nw(H), h_wg((size_t)NG * H), h_wd((size_t)ND * H), h_lnw(ND), h_wu((size_t)H * ND);
        for (auto& x : h_st) x = fdist(rng);
        for (int r = 0; r < R; ++r) h_rd[r] = 0.3f + 0.2f * r;
        for (auto& x : h_lat_f32) x = fdist(rng);
        for (auto& x : h_nw)  x = f32_to_bf16(0.8f);
        for (auto& x : h_wg)  x = f32_to_bf16(fdist(rng) * 0.1f);
        for (auto& x : h_wd)  x = f32_to_bf16(fdist(rng) * 0.1f);
        for (auto& x : h_lnw) x = f32_to_bf16(1.0f);
        for (auto& x : h_wu)  x = f32_to_bf16(fdist(rng) * 0.1f);

        float *d_st, *d_rd, *d_r1, *d_r2, *d_lf;
        __nv_bfloat16 *d_nw, *d_wg, *d_wd, *d_sc, *d_l1, *d_l2, *d_lnw, *d_ln, *d_wu, *d_u1, *d_u2;
        cudaMalloc(&d_st, h_st.size() * 4); cudaMalloc(&d_rd, R * 4);
        cudaMalloc(&d_r1, NG * 4); cudaMalloc(&d_r2, NG * 4); cudaMalloc(&d_lf, ND * 4);
        cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_wg, h_wg.size() * 2); cudaMalloc(&d_wd, h_wd.size() * 2);
        cudaMalloc(&d_sc, H * 2); cudaMalloc(&d_l1, ND * 2); cudaMalloc(&d_l2, ND * 2);
        cudaMalloc(&d_lnw, ND * 2); cudaMalloc(&d_ln, ND * 2); cudaMalloc(&d_wu, h_wu.size() * 2);
        cudaMalloc(&d_u1, H * 2); cudaMalloc(&d_u2, H * 2);
        cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rd, h_rd.data(), R * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lf, h_lat_f32.data(), ND * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_lnw, h_lnw.data(), ND * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice);

        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        nc_wide_read_rmsnorm(d_st, d_rd, d_nw, d_sc, 1, H, R, 1e-5f, nullptr, true);
        nc_bf16_linear_f32(cublas, d_sc, d_wg, d_r1, 1, NG, H, nullptr);
        nc_bf16_linear(cublas, d_sc, d_wd, d_l1, 1, ND, H, nullptr);
        nc_route_down_fused(d_st, d_rd, d_nw, d_wg, d_wd, d_r2, d_l2, NG, ND, 1e-5f, nullptr, true);

        nc_rmsnorm_f32_to_bf16(d_lf, d_lnw, d_ln, 1, ND, 1e-5f, nullptr);
        nc_bf16_linear(cublas, d_ln, d_wu, d_u1, 1, H, ND, nullptr);
        nc_rmsnorm_f32_up_fused(d_lf, d_lnw, d_wu, d_u2, H, 1e-5f, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> r1(NG), r2(NG);
        std::vector<uint16_t> l1(ND), l2(ND), u1(H), u2(H);
        cudaMemcpy(r1.data(), d_r1, NG * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(r2.data(), d_r2, NG * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), d_l1, ND * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(l2.data(), d_l2, ND * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(u1.data(), d_u1, H * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(u2.data(), d_u2, H * 2, cudaMemcpyDeviceToHost);

        int rd_mis = 0, up_mis = 0;
        for (int i = 0; i < NG; ++i) if (std::abs(r1[i] - r2[i]) > 1e-5f) rd_mis++;
        for (int i = 0; i < ND; ++i) if (l1[i] != l2[i]) rd_mis++;
        for (int i = 0; i < H; ++i)  if (u1[i] != u2[i]) up_mis++;
        if (rd_mis != 0 || up_mis != 0) ok = false;
        std::printf("[%s] Fused trunk (route_down + rmsnorm_f32_up): rd_mis=%d up_mis=%d\n",
                    (rd_mis == 0 && up_mis == 0) ? "PASS/CHECK" : "FAIL", rd_mis, up_mis);

        cublasDestroy(cublas);
        cudaFree(d_st); cudaFree(d_rd); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_lf);
        cudaFree(d_nw); cudaFree(d_wg); cudaFree(d_wd); cudaFree(d_sc); cudaFree(d_l1); cudaFree(d_l2);
        cudaFree(d_lnw); cudaFree(d_ln); cudaFree(d_wu); cudaFree(d_u1); cudaFree(d_u2);
    }

    // 3. Vectorized Volta nc_argmax_f32 (V=262144, non-multiple V=131075, and 6-row verify stride)
    {
        const int vs[2] = {262144, 131075};
        int bad = 0;
        for (int V : vs) {
            std::vector<float> h_lg(V);
            for (auto& x : h_lg) x = fdist(rng);
            const int peak = V - 3;
            h_lg[(size_t)peak] = 12.345f;
            float *d_lg, *d_mv;
            int32_t *d_id;
            cudaMalloc(&d_lg, (size_t)V * 4);
            cudaMalloc(&d_mv, 128 * 4);
            cudaMalloc(&d_id, 128 * 4);
            cudaMemcpy(d_lg, h_lg.data(), (size_t)V * 4, cudaMemcpyHostToDevice);
            nc_argmax_f32(d_lg, V, d_id, d_mv, nullptr);
            int32_t got = -1;
            cudaMemcpy(&got, d_id, 4, cudaMemcpyDeviceToHost);
            if (got != peak) bad++;
            cudaFree(d_lg); cudaFree(d_mv); cudaFree(d_id);
        }
        // Multi-row verify stride (6 rows in 128-elem argmax buffer, regression for P0-1)
        {
            const int V = 262144, rows = 6;
            std::vector<float> h_lg((size_t)rows * V, -1.0f);
            int peaks[6] = {7, 65535, 131071, 200003, 262140, 262143};
            for (int r = 0; r < rows; ++r) h_lg[(size_t)r * V + peaks[r]] = 9.5f;
            float *d_lg, *d_mv;
            int32_t *d_id;
            cudaMalloc(&d_lg, h_lg.size() * 4);
            cudaMalloc(&d_mv, 128 * 4);
            cudaMalloc(&d_id, 128 * 4);
            cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, cudaMemcpyHostToDevice);
            for (int r = 0; r < rows; ++r) {
                nc_argmax_f32(d_lg + (size_t)r * V, V, d_id + r, d_mv + r, nullptr);
            }
            int32_t got[6] = {};
            cudaMemcpy(got, d_id, sizeof(got), cudaMemcpyDeviceToHost);
            for (int r = 0; r < rows; ++r) if (got[r] != peaks[r]) bad++;
            cudaFree(d_lg); cudaFree(d_mv); cudaFree(d_id);
        }
        if (bad != 0) ok = false;
        std::printf("[%s] Volta float4 nc_argmax_f32 (V=262144, 131075, 6-row verify): bad=%d\n", bad == 0 ? "PASS/CHECK" : "FAIL", bad);
    }

    // 4. Q81Il (Q8_0 M=2,4,6,8) and SMEM K-quant (Q4_K M=4,8) vs M=1 parity
    {
        const int K = 1024, N = 256;
        auto make_fp16 = [](float f) -> uint16_t {
            uint32_t u = 0; std::memcpy(&u, &f, 4);
            uint32_t sign = (u >> 16) & 0x8000u;
            int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (u >> 13) & 0x3FFu;
            return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
        };
        const uint16_t d16 = make_fp16(0.02f);
        std::vector<uint8_t> h_wq8((size_t)N * (K >> 5) * 34u);
        for (size_t b = 0; b < (size_t)N * (K >> 5); ++b) {
            uint8_t* p = h_wq8.data() + b * 34u;
            std::memcpy(p, &d16, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t)(int8_t)((int)(rng() % 121) - 60);
        }
        std::vector<uint16_t> h_a(8 * K);
        for (auto& x : h_a) x = f32_to_bf16(fdist(rng));

        uint8_t *d_w, *d_act;
        __nv_bfloat16 *d_a, *d_c1, *d_cm;
        cudaMalloc(&d_w, h_wq8.size());
        cudaMalloc(&d_act, (size_t)8 * nc_act_img_col_bytes(K));
        cudaMalloc(&d_a, h_a.size() * 2);
        cudaMalloc(&d_c1, (size_t)8 * N * 2);
        cudaMalloc(&d_cm, (size_t)8 * N * 2);
        cudaMemcpy(d_w, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

        NcLinearWeight W{};
        W.qtype = NcQuantType::Q8_0; W.raw = d_w; W.N = N; W.K = K;
        cublasHandle_t cublas = nullptr; cublasCreate(&cublas);
        for (int r = 0; r < 8; ++r) {
            nc_kquant_linear(cublas, d_a + (size_t)r * K, nullptr, W, d_c1 + (size_t)r * N, 1, nullptr, d_act, nullptr);
        }
        double min_cos = 1.0;
        for (int M : {2, 4, 6, 8}) {
            nc_kquant_linear(cublas, d_a, nullptr, W, d_cm, M, nullptr, d_act, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint16_t> c1((size_t)M * N), cm((size_t)M * N);
            cudaMemcpy(c1.data(), d_c1, c1.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(cm.data(), d_cm, cm.size() * 2, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < c1.size(); ++i) {
                double a = bf16_to_f32(c1[i]), b = bf16_to_f32(cm[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(na * nb) + 1e-12));
        }
        if (!(std::isfinite(min_cos) && min_cos > 0.9999)) ok = false;
        std::printf("[%s] Q81Il SMEM GEMV parity (Q8_0 M=2,4,6,8 vs M=1): min_cos=%.7f\n",
                    (min_cos > 0.9999) ? "PASS/CHECK" : "FAIL", min_cos);
        // Also verify Q4_K SMEM GEMV path (M=4, 8 vs M=1)
        std::vector<uint8_t> h_wq4((size_t)N * (K >> 8) * 144u);
        const uint16_t dm16 = make_fp16(0.01f);
        for (size_t sb = 0; sb < (size_t)N * (K >> 8); ++sb) {
            uint8_t* p = h_wq4.data() + sb * 144u;
            for (size_t i = 0; i < 144u; ++i) p[i] = (uint8_t)(rng() & 0xFFu);
            std::memcpy(p + 0, &d16, 2);
            std::memcpy(p + 2, &dm16, 2);
        }
        uint8_t* d_wq4 = nullptr;
        cudaMalloc(&d_wq4, h_wq4.size());
        cudaMemcpy(d_wq4, h_wq4.data(), h_wq4.size(), cudaMemcpyHostToDevice);
        NcLinearWeight W4{};
        W4.qtype = NcQuantType::Q4_K; W4.raw = d_wq4; W4.N = N; W4.K = K;
        for (int r = 0; r < 8; ++r) {
            nc_kquant_linear(cublas, d_a + (size_t)r * K, nullptr, W4, d_c1 + (size_t)r * N, 1, nullptr, d_act, nullptr);
        }
        double min_cos_q4 = 1.0;
        for (int M : {4, 8}) {
            nc_kquant_linear(cublas, d_a, nullptr, W4, d_cm, M, nullptr, d_act, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint16_t> c1((size_t)M * N), cm((size_t)M * N);
            cudaMemcpy(c1.data(), d_c1, c1.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(cm.data(), d_cm, cm.size() * 2, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < c1.size(); ++i) {
                double a = bf16_to_f32(c1[i]), b = bf16_to_f32(cm[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
            min_cos_q4 = std::min(min_cos_q4, dot / (std::sqrt(na * nb) + 1e-12));
        }
        if (!(std::isfinite(min_cos_q4) && min_cos_q4 > 0.9999)) ok = false;
        std::printf("[%s] Q4_K SMEM GEMV parity (M=4,8 vs M=1): min_cos=%.7f\n",
                    (min_cos_q4 > 0.9999) ? "PASS/CHECK" : "FAIL", min_cos_q4);
        cudaFree(d_wq4);
        cublasDestroy(cublas);
        cudaFree(d_w); cudaFree(d_act); cudaFree(d_a); cudaFree(d_c1); cudaFree(d_cm);
    }

    return ok;
}

static bool test_milestone5_gdp_inplace_and_fast_topk() {
    std::mt19937 rng(550055);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    bool ok = true;

    // 1. In-place strided GDP prefill vs split6 + conv1d + recurrence + o_norm (edge lengths T=1,2,3,77,256,260)
    const int gdp_ts[] = {1, 2, 3, 77, 256, 260};
    for (int ci = 0; ci < 6; ++ci) {
        const bool prebaked = (ci & 1) != 0;
        const bool hh_outer = (ci & 1) != 0;
        const int T = gdp_ts[ci];
        const int H = 24, dq = 3072, dk = 9216, dv = 4608, dg = 1536, dd = 24, db = 72;
        const int FUSED = 18528;

        std::vector<uint16_t> h_fused((size_t)T * FUSED);
        std::vector<uint16_t> h_qw((size_t)dq * 4), h_kw((size_t)dk * 4), h_vw((size_t)dv * 4), h_onw(dg);
        std::vector<uint16_t> h_qs((size_t)dq * 3), h_ks((size_t)dk * 3), h_vs((size_t)dv * 3);
        std::vector<float> h_A(H), h_dt(H), h_ssm((size_t)H * 64 * 128);
        for (auto& x : h_fused) x = f32_to_bf16(fdist(rng));
        for (auto& x : h_qw)    x = f32_to_bf16(fdist(rng));
        for (auto& x : h_kw)    x = f32_to_bf16(fdist(rng));
        for (auto& x : h_vw)    x = f32_to_bf16(fdist(rng));
        for (auto& x : h_onw)   x = f32_to_bf16(0.5f + std::abs(fdist(rng)));
        for (auto& x : h_qs)    x = f32_to_bf16(fdist(rng));
        for (auto& x : h_ks)    x = f32_to_bf16(fdist(rng));
        for (auto& x : h_vs)    x = f32_to_bf16(fdist(rng));
        for (int h = 0; h < H; ++h) {
            h_A[h] = prebaked ? -std::exp(-2.0f + 0.05f * h) : (-2.0f + 0.05f * h);
            h_dt[h] = -0.3f + 0.02f * h;
        }
        for (auto& x : h_ssm) x = fdist(rng) * 0.2f;

        __nv_bfloat16 *d_fused, *d_q, *d_k, *d_v, *d_g, *d_d, *d_b;
        __nv_bfloat16 *d_qc, *d_kc, *d_vc, *d_qw, *d_kw, *d_vw, *d_onw;
        __nv_bfloat16 *d_qs1, *d_ks1, *d_vs1, *d_qs2, *d_ks2, *d_vs2;
        __nv_bfloat16 *d_o1, *d_o2, *d_on1, *d_on2, *d_halo;
        float *d_A, *d_dt, *d_ssm1, *d_ssm2;

        cudaMalloc(&d_fused, h_fused.size() * 2);
        cudaMalloc(&d_q, (size_t)T * dq * 2); cudaMalloc(&d_k, (size_t)T * dk * 2); cudaMalloc(&d_v, (size_t)T * dv * 2);
        cudaMalloc(&d_g, (size_t)T * dg * 2); cudaMalloc(&d_d, (size_t)T * dd * 2); cudaMalloc(&d_b, (size_t)T * db * 2);
        cudaMalloc(&d_qc, (size_t)T * dq * 2); cudaMalloc(&d_kc, (size_t)T * dk * 2); cudaMalloc(&d_vc, (size_t)T * dv * 2);
        cudaMalloc(&d_qw, h_qw.size() * 2); cudaMalloc(&d_kw, h_kw.size() * 2); cudaMalloc(&d_vw, h_vw.size() * 2);
        cudaMalloc(&d_onw, dg * 2);
        cudaMalloc(&d_qs1, h_qs.size() * 2); cudaMalloc(&d_ks1, h_ks.size() * 2); cudaMalloc(&d_vs1, h_vs.size() * 2);
        cudaMalloc(&d_qs2, h_qs.size() * 2); cudaMalloc(&d_ks2, h_ks.size() * 2); cudaMalloc(&d_vs2, h_vs.size() * 2);
        cudaMalloc(&d_o1, (size_t)T * dg * 2); cudaMalloc(&d_o2, (size_t)T * dg * 2);
        cudaMalloc(&d_on1, (size_t)T * dg * 2); cudaMalloc(&d_on2, (size_t)T * dg * 2);
        cudaMalloc(&d_halo, (size_t)((T + 255) / 256) * 3 * 16896 * 2);
        cudaMalloc(&d_A, H * 4); cudaMalloc(&d_dt, H * 4);
        cudaMalloc(&d_ssm1, h_ssm.size() * 4); cudaMalloc(&d_ssm2, h_ssm.size() * 4);

        cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_onw, h_onw.data(), dg * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qs1, h_qs.data(), h_qs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ks1, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vs1, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_qs2, h_qs.data(), h_qs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ks2, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vs2, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ssm1, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ssm2, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);

        // Reference path
        nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T, nullptr);
        nc_gdp_conv1d_silu_qkv(d_q, d_qc, d_qs1, d_qw, dq, d_k, d_kc, d_ks1, d_kw, dk, d_v, d_vc, d_vs1, d_vw, dv, T, nullptr);
        nc_gdp_recurrence(d_qc, d_kc, d_vc, d_d, d_b, d_A, d_dt, d_ssm1, d_o1, T, H, 128, 64, 3, -5.0f, nullptr, nullptr, prebaked, hh_outer);
        nc_gdp_o_norm_gated(d_o1, d_g, d_onw, d_on1, T, H, 64, 1e-5f, nullptr);

        // New in-place strided prefill path (modifies d_fused in place)
        nc_gdp_prefill_inplace_fused(d_fused, d_qs2, d_qw, d_ks2, d_kw, d_vs2, d_vw, d_halo,
                                     d_A, d_dt, d_ssm2, d_o2, d_onw, d_on2,
                                     T, H, -5.0f, 1e-5f, nullptr, prebaked, hh_outer);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o1((size_t)T * dg), o2((size_t)T * dg);
        std::vector<float> s1(h_ssm.size()), s2(h_ssm.size());
        cudaMemcpy(o1.data(), d_on1, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), d_on2, o2.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), d_ssm1, s1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s2.data(), d_ssm2, s2.size() * 4, cudaMemcpyDeviceToHost);

        double d_o = 0, na_o = 0, nb_o = 0, d_s = 0, na_s = 0, nb_s = 0;
        for (size_t i = 0; i < o1.size(); ++i) {
            double a = bf16_to_f32(o1[i]), b = bf16_to_f32(o2[i]);
            d_o += a * b; na_o += a * a; nb_o += b * b;
        }
        for (size_t i = 0; i < s1.size(); ++i) {
            double a = s1[i], b = s2[i];
            d_s += a * b; na_s += a * a; nb_s += b * b;
        }
        double ocos = d_o / (std::sqrt(na_o * nb_o) + 1e-12);
        double scos = d_s / (std::sqrt(na_s * nb_s) + 1e-12);
        bool pass = (ocos > 0.9999 && scos > 0.99999);
        if (!pass) ok = false;
        std::printf("[%s] GDP In-Place Strided Prefill (mode=%s, T=%d): out_cos=%.7f ssm_cos=%.7f\n",
                    pass ? "PASS/CHECK" : "FAIL", prebaked ? "GGUF/hh_outer" : "ST", T, ocos, scos);

        cudaFree(d_fused); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_d); cudaFree(d_b);
        cudaFree(d_qc); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_vw); cudaFree(d_onw);
        cudaFree(d_qs1); cudaFree(d_ks1); cudaFree(d_vs1); cudaFree(d_qs2); cudaFree(d_ks2); cudaFree(d_vs2);
        cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_on1); cudaFree(d_on2); cudaFree(d_halo);
        cudaFree(d_A); cudaFree(d_dt); cudaFree(d_ssm1); cudaFree(d_ssm2);
    }

    // 2. Fast deterministic Top-K (k_dsa_topk_det_fast): exact ascending order & lowest-index tie-breaking
    {
        const int T = 4, idx_h = 4, idx_d = 128, topk = 256, pos_start = 4096;
        const int max_kv = pos_start + T;
        std::vector<uint16_t> h_q((size_t)T * idx_h * idx_d), h_w((size_t)T * idx_h), h_k((size_t)max_kv * idx_d);
        for (auto& x : h_q) x = f32_to_bf16(fdist(rng));
        for (auto& x : h_w) x = f32_to_bf16(0.5f + std::abs(fdist(rng)));
        for (auto& x : h_k) x = f32_to_bf16(fdist(rng));

        __nv_bfloat16 *d_q, *d_w, *d_k;
        float *d_sc;
        int32_t *d_tk;
        cudaMalloc(&d_q, h_q.size() * 2); cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_k, h_k.size() * 2);
        cudaMalloc(&d_sc, (size_t)T * max_kv * 4); cudaMalloc(&d_tk, (size_t)T * topk * 4);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);

        nc_dsa_indexer_topk(d_q, d_w, d_k, d_sc, d_tk, pos_start, T, idx_h, idx_d, topk, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> sc((size_t)T * max_kv);
        std::vector<int32_t> tk((size_t)T * topk);
        cudaMemcpy(sc.data(), d_sc, sc.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(tk.data(), d_tk, tk.size() * 4, cudaMemcpyDeviceToHost);

        int bad = 0;
        for (int t = 0; t < T; ++t) {
            const int kv_len = pos_start + t + 1;
            std::vector<int32_t> ref(kv_len);
            for (int j = 0; j < kv_len; ++j) ref[j] = j;
            const float* row = sc.data() + (size_t)t * max_kv;
            std::partial_sort(ref.begin(), ref.begin() + topk, ref.end(), [&](int a, int b) {
                if (row[a] != row[b]) return row[a] > row[b];
                return a < b;
            });
            ref.resize(topk);
            std::sort(ref.begin(), ref.end());
            for (int i = 0; i < topk; ++i) {
                if (tk[(size_t)t * topk + i] != ref[(size_t)i]) bad++;
            }
        }
        if (bad != 0) ok = false;
        std::printf("[%s] Fast deterministic Top-K (T=%d, kv=%d, K=%d): mismatch=%d\n",
                    bad == 0 ? "PASS/CHECK" : "FAIL", T, max_kv, topk, bad);
        cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc); cudaFree(d_tk);

        // Edge cases for k_dsa_topk_det_fast: kv_len <= topk, kv_len % 4 != 0, all-equal ties, d_pos_start != nullptr
        {
            const int e_topk = 64, e_cap = 300;
            std::vector<uint16_t> eq((size_t)idx_h * idx_d, f32_to_bf16(0.25f));
            std::vector<uint16_t> ew((size_t)idx_h, f32_to_bf16(1.0f));
            std::vector<uint16_t> ek((size_t)e_cap * idx_d, f32_to_bf16(0.25f)); // identical keys -> 100% ties!
            __nv_bfloat16 *deq, *dew, *dek;
            float* desc;
            int32_t *detk, *dpos;
            cudaMalloc(&deq, eq.size() * 2); cudaMalloc(&dew, ew.size() * 2); cudaMalloc(&dek, ek.size() * 2);
            cudaMalloc(&desc, (size_t)e_cap * 4); cudaMalloc(&detk, (size_t)e_topk * 4); cudaMalloc(&dpos, 4);
            cudaMemcpy(deq, eq.data(), eq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dew, ew.data(), ew.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dek, ek.data(), ek.size() * 2, cudaMemcpyHostToDevice);

            int ebad = 0;
            // (a) kv_len = 25 <= topk = 64 (non-mult-4, tail must be -1)
            int pos_a = 24;
            cudaMemcpy(dpos, &pos_a, 4, cudaMemcpyHostToDevice);
            nc_dsa_indexer_topk(deq, dew, dek, desc, detk, 0, 1, idx_h, idx_d, e_topk, nullptr, nullptr, false, false, dpos, e_cap);
            cudaDeviceSynchronize();
            std::vector<int32_t> out_a(e_topk);
            cudaMemcpy(out_a.data(), detk, out_a.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < e_topk; ++i) if (out_a[(size_t)i] != ((i < 25) ? i : -1)) ebad++;

            // (b) kv_len = 131 > topk = 64 (non-mult-4, 100% ties -> lowest-index tie-breaking must emit 0..63)
            int pos_b = 130;
            cudaMemcpy(dpos, &pos_b, 4, cudaMemcpyHostToDevice);
            nc_dsa_indexer_topk(deq, dew, dek, desc, detk, 0, 1, idx_h, idx_d, e_topk, nullptr, nullptr, false, false, dpos, e_cap);
            cudaDeviceSynchronize();
            std::vector<int32_t> out_b(e_topk);
            cudaMemcpy(out_b.data(), detk, out_b.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < e_topk; ++i) if (out_b[(size_t)i] != i) ebad++;

            if (ebad != 0) ok = false;
            std::printf("[%s] Fast deterministic Top-K edge cases (kv<=K, kv%%4!=0, 100%% ties, d_pos): bad=%d\n",
                        ebad == 0 ? "PASS/CHECK" : "FAIL", ebad);
            cudaFree(deq); cudaFree(dew); cudaFree(dek); cudaFree(desc); cudaFree(detk); cudaFree(dpos);
        }
    }

    return ok;
}

#include "strata/spec/draft_policy.hpp"

static bool test_milestone6_draft_policy() {
    strata::spec::DraftPolicy pol(6, 0.03);
    // Warm up MTP (t=4, ~2.5 tokens/round at 40ms) vs lookup (long match=12, 4/4 accepted at 45ms)
    for (int i = 0; i < 12; ++i) {
        pol.observe(false, 4, 2, 0, 40.0);
        pol.observe(true, 5, 4, 12, 45.0);
    }
    auto p_good = pol.choose(4, 4, 12);
    // Short match=3 with 0/4 accepted at 50ms -> policy should reject lookup and prefer MTP
    for (int i = 0; i < 12; ++i) {
        pol.observe(true, 5, 0, 3, 50.0);
    }
    auto p_bad = pol.choose(4, 4, 3);
    bool ok = (p_good.lookup && p_good.t >= 4 && !p_bad.lookup && p_bad.t == 4);
    std::printf("[%s] Cost-based DraftPolicy (good_match=%d/t=%d, bad_match=%d/t=%d): %s\n",
                ok ? "PASS/CHECK" : "FAIL", (int)p_good.lookup, p_good.t, (int)p_bad.lookup, p_bad.t,
                ok ? "OK" : "MISMATCH");
    return ok;
}

static bool test_dflash2_spec_sampling() {
    // 1. Verify nc_spec_accept_or_resample_q preserves exact target distribution p over 200k draws
    const int V = 8;
    const float target_lg[V] = {2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f, -2.0f};
    const NcSamplingParams sp{1.0f, 1.0f, 0.005f, 0};
    NcSamplingDist d;
    nc_sampling_dist(target_lg, V, sp, d);
    std::vector<double> p_true(V, 0.0);
    for (size_t i = 0; i < d.ids.size(); ++i) p_true[d.ids[i]] = d.w[i] / d.total;

    // Skewed draft distribution q over 4 candidates (deliberately different from p)
    const int32_t cand[4] = {0, 2, 3, 5};
    const float q_probs[4] = {0.50f, 0.25f, 0.15f, 0.10f};

    std::mt19937_64 rng(20261228ULL);
    std::discrete_distribution<int> q_draw(q_probs, q_probs + 4);
    const int N = 200000;
    std::vector<int> counts(V, 0);
    int acc_cnt = 0;
    for (int i = 0; i < N; ++i) {
        const int draft = cand[q_draw(rng)];
        bool accepted = false;
        const int tok = nc_spec_accept_or_resample_q(d, draft, cand, q_probs, 4, rng, accepted);
        if (tok < 0 || tok >= V) {
            std::printf("[FAIL] dflash2_spec_sampling: out-of-range token %d\n", tok);
            return false;
        }
        counts[tok]++;
        if (accepted) acc_cnt++;
    }
    double max_err = 0.0;
    for (int v = 0; v < V; ++v) {
        const double emp = (double)counts[v] / (double)N;
        max_err = std::max(max_err, std::fabs(emp - p_true[v]));
    }
    if (max_err > 0.008) {
        std::printf("[FAIL] dflash2_spec_sampling: distribution max_err=%.5f > 0.008\n", max_err);
        return false;
    }

    // 2. Verify nc_spec_verify_dflash2 chain greedy + bonus token
    const int32_t chain_drafts[3] = {0, 1, 2};
    const int32_t chain_cand[3 * 2] = {0, 1, 1, 2, 2, 3};
    const float chain_q[3 * 2] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    const float lg_rows[4][4] = {
        {5.0f, 0.0f, 0.0f, 0.0f}, // argmax 0 (accept)
        {0.0f, 5.0f, 0.0f, 0.0f}, // argmax 1 (accept)
        {0.0f, 0.0f, 0.0f, 5.0f}, // argmax 3 != 2 (reject -> emit 3)
        {0.0f, 0.0f, 5.0f, 0.0f},
    };
    std::vector<int> out;
    const NcSamplingParams sp_g{0.0f, 1.0f, 0.0f, 0};
    int acc = nc_spec_verify_dflash2(chain_drafts, chain_cand, chain_q, 3, 2, 4, sp_g,
                                     [&](int idx) { return lg_rows[idx]; }, rng, out);
    if (acc != 2 || out.size() != 3 || out[0] != 0 || out[1] != 1 || out[2] != 3) {
        std::printf("[FAIL] dflash2_spec_sampling greedy chain: acc=%d size=%zu\n", acc, out.size());
        return false;
    }

    // 3. Verify nc_bf16_to_f32_copy and nc_f32_to_bf16_copy round-trip on GPU
    const int M = 512;
    std::vector<float> h_in(M), h_out(M, 0.0f);
    for (int i = 0; i < M; ++i) h_in[i] = (float)(i - 256) * 0.25f;
    float *d_in = nullptr, *d_out = nullptr;
    __nv_bfloat16* d_bf = nullptr;
    auto cu_ok = [&](cudaError_t ce, const char* what) -> bool {
        if (ce == cudaSuccess) return true;
        std::printf("[FAIL] dflash2_spec_sampling %s: %s\n", what, cudaGetErrorString(ce));
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        if (d_bf) cudaFree(d_bf);
        return false;
    };
    if (!cu_ok(cudaMalloc(&d_in, M * sizeof(float)), "cudaMalloc d_in")) return false;
    if (!cu_ok(cudaMalloc(&d_out, M * sizeof(float)), "cudaMalloc d_out")) return false;
    if (!cu_ok(cudaMalloc(&d_bf, M * sizeof(__nv_bfloat16)), "cudaMalloc d_bf")) return false;
    if (!cu_ok(cudaMemcpy(d_in, h_in.data(), M * sizeof(float), cudaMemcpyHostToDevice), "H2D")) return false;
    nc_f32_to_bf16_copy(d_in, d_bf, M, nullptr);
    nc_bf16_to_f32_copy(d_bf, d_out, M, nullptr);
    if (!cu_ok(cudaGetLastError(), "copy kernels")) return false;
    if (!cu_ok(cudaMemcpy(h_out.data(), d_out, M * sizeof(float), cudaMemcpyDeviceToHost), "D2H")) return false;
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_bf);
    float rt_err = 0.0f;
    for (int i = 0; i < M; ++i) rt_err = std::max(rt_err, std::fabs(h_out[i] - h_in[i]));
    if (rt_err > 1e-2f) {
        std::printf("[FAIL] dflash2 bf16<->f32 round-trip max_err=%.5f\n", rt_err);
        return false;
    }
    std::printf("[PASS] dflash2_spec_sampling (max_err=%.5f, acc_rate=%.1f%%, bf16_rt=%.5f)\n",
                max_err, 100.0 * (double)acc_cnt / (double)N, rt_err);
    return true;
}

static bool test_kv_stream_parity() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] kv_stream_parity: canMapHostMemory=0\n");
        return true;
    }

    const int max_ctx      = 12288;
    const int resident_cap = 4096;
    const int topk         = 2048;
    const int head_dim     = 256;
    const int n_heads      = 16;
    const int total_toks   = 10000;
    const int max_chunks   = (max_ctx + kNcKvHostChunkTokens - 1) / kNcKvHostChunkTokens;
    const NcKvType types[] = {NcKvType::BF16, NcKvType::Q8_0, NcKvType::Q4_0};

    std::mt19937 rng(7771);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint16_t> h_k_all((size_t)total_toks * head_dim);
    std::vector<uint16_t> h_v_all((size_t)total_toks * head_dim);
    for (size_t i = 0; i < h_k_all.size(); ++i) {
        h_k_all[i] = f32_to_bf16(nd(rng));
        h_v_all[i] = f32_to_bf16(nd(rng));
    }
    const int T_tile = 12;
    std::vector<uint16_t> h_q((size_t)T_tile * n_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(nd(rng));

    // Deterministic unique sparse indices across [0, total_toks) for T_tile rows
    std::vector<int32_t> h_idx_orig((size_t)T_tile * topk);
    for (int t = 0; t < T_tile; ++t) {
        std::vector<int32_t> pool(total_toks);
        for (int i = 0; i < total_toks; ++i) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < topk; ++j) h_idx_orig[(size_t)t * topk + j] = pool[j];
    }

    __nv_bfloat16 *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_st = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;
    int32_t *d_idx_ref = nullptr, *d_idx_st = nullptr;
    cudaMalloc(&d_k_in, (size_t)512 * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc(&d_v_in, (size_t)512 * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_ref, h_q.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_st, h_q.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_split_o, (size_t)T_tile * n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)T_tile * n_heads * 32 * 2 * sizeof(float));
    cudaMalloc(&d_idx_ref, h_idx_orig.size() * sizeof(int32_t));
    cudaMalloc(&d_idx_st, h_idx_orig.size() * sizeof(int32_t));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    bool ok = true;
    for (NcKvType kt : types) {
        const size_t rb = nc_kv_row_bytes(head_dim, kt);
        void *d_k_ref = nullptr, *d_v_ref = nullptr, *d_k_st = nullptr, *d_v_st = nullptr;
        cudaMalloc(&d_k_ref, (size_t)max_ctx * rb);
        cudaMalloc(&d_v_ref, (size_t)max_ctx * rb);
        cudaMalloc(&d_k_st, (size_t)resident_cap * rb);
        cudaMalloc(&d_v_st, (size_t)resident_cap * rb);

        NcKvStreamState st;
        st.row_bytes = rb;
        st.map.max_ctx = max_ctx;
        st.map.resident_cap = resident_cap;
        st.map.max_chunks = max_chunks;
        cudaMalloc(&st.map.pos_to_slot, (size_t)max_ctx * sizeof(int32_t));
        cudaMalloc(&st.map.slot_to_pos, (size_t)resident_cap * sizeof(int32_t));
        cudaMalloc(&st.map.slot_stamp, (size_t)resident_cap * sizeof(int32_t));
        cudaMalloc(&st.map.slot_ref, (size_t)resident_cap * sizeof(int32_t));
        cudaMalloc(&st.map.miss_pos, (size_t)resident_cap * sizeof(int32_t));
        cudaMalloc(&st.map.miss_slot, (size_t)resident_cap * sizeof(int32_t));
        cudaMalloc(&st.map.ctl, (size_t)kNcKvCtlInts * sizeof(int32_t));
        cudaMalloc(&st.d_host_k_table, (size_t)max_chunks * sizeof(uint8_t*));
        cudaMalloc(&st.d_host_v_table, (size_t)max_chunks * sizeof(uint8_t*));
        st.map.d_host_k_chunks = st.d_host_k_table;
        st.map.d_host_v_chunks = st.d_host_v_table;
        st.host_k_ptrs.assign((size_t)max_chunks, nullptr);
        st.host_v_ptrs.assign((size_t)max_chunks, nullptr);
        st.dev_k_ptrs.assign((size_t)max_chunks, nullptr);
        st.dev_v_ptrs.assign((size_t)max_chunks, nullptr);
        const size_t chunk_bytes = (size_t)kNcKvHostChunkTokens * rb;
        for (int c = 0; c < max_chunks; ++c) {
            void *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
            cudaHostAlloc(&hk, chunk_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            cudaHostAlloc(&hv, chunk_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            cudaHostGetDevicePointer(&dk, hk, 0);
            cudaHostGetDevicePointer(&dv, hv, 0);
            st.host_k_ptrs[(size_t)c] = hk;
            st.host_v_ptrs[(size_t)c] = hv;
            st.dev_k_ptrs[(size_t)c] = static_cast<uint8_t*>(dk);
            st.dev_v_ptrs[(size_t)c] = static_cast<uint8_t*>(dv);
            st.allocated_chunks = c + 1;
        }
        cudaMemcpy(st.d_host_k_table, st.dev_k_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
        cudaMemcpy(st.d_host_v_table, st.dev_v_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
        st.active_slots = resident_cap;
        nc_kv_stream_reset(st.map, resident_cap, nullptr);

        // Append 10,000 tokens in chunks of 512
        for (int p = 0; p < total_toks; p += 512) {
            const int tc = std::min(512, total_toks - p);
            cudaMemcpy(d_k_in, h_k_all.data() + (size_t)p * head_dim, (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_v_in, h_v_all.data() + (size_t)p * head_dim, (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice);
            nc_kv_cache_append(d_k_in, d_v_in, d_k_ref, d_v_ref, p, tc, head_dim, nullptr, kt);
            nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, p, tc, head_dim, nullptr, kt);
        }

        // Overwrite positions [5000..5007] (rollback/re-append test)
        std::vector<uint16_t> h_ow((size_t)8 * head_dim);
        for (size_t i = 0; i < h_ow.size(); ++i) h_ow[i] = f32_to_bf16(nd(rng));
        cudaMemcpy(d_k_in, h_ow.data(), h_ow.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v_in, h_ow.data(), h_ow.size() * 2, cudaMemcpyHostToDevice);
        nc_kv_cache_append(d_k_in, d_v_in, d_k_ref, d_v_ref, 5000, 8, head_dim, nullptr, kt);
        nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, 5000, 8, head_dim, nullptr, kt);

        // 1) T=1 decode test + repeat hit test
        cudaMemcpy(d_idx_ref, h_idx_orig.data(), (size_t)topk * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_idx_st,  h_idx_orig.data(), (size_t)topk * sizeof(int32_t), cudaMemcpyHostToDevice);
        nc_mqa_attention(d_q, d_k_ref, d_v_ref, d_idx_ref, topk, d_out_ref, d_split_o, d_split_ml,
                         total_toks - 1, 1, n_heads, head_dim, nullptr, nullptr, kt, false);
        nc_kv_stream_resolve(st.map, d_k_st, d_v_st, d_idx_st, topk, rb, nullptr);
        nc_mqa_attention(d_q, d_k_st, d_v_st, d_idx_st, topk, d_out_st, d_split_o, d_split_ml,
                         total_toks - 1, 1, n_heads, head_dim, nullptr, nullptr, kt, false);
        cudaDeviceSynchronize();
        const NcKvStreamCounters c1 = nc_kv_stream_read_counters(st.map, 0);

        // Repeat exact same T=1 indices -> must have 0 additional misses
        cudaMemcpy(d_idx_st, h_idx_orig.data(), (size_t)topk * sizeof(int32_t), cudaMemcpyHostToDevice);
        nc_kv_stream_resolve(st.map, d_k_st, d_v_st, d_idx_st, topk, rb, nullptr);
        cudaDeviceSynchronize();
        const NcKvStreamCounters c2 = nc_kv_stream_read_counters(st.map, 0);

        std::vector<uint16_t> o_ref((size_t)n_heads * head_dim), o_st((size_t)n_heads * head_dim);
        cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_st.data(),  d_out_st,  o_st.size() * 2,  cudaMemcpyDeviceToHost);
        float max_d1 = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            max_d1 = std::max(max_d1, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_st[i])));
        }

        // 2) Tiled prefill T=12 (> resident_cap / topk = 2)
        cudaMemcpy(d_idx_ref, h_idx_orig.data(), h_idx_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_idx_st,  h_idx_orig.data(), h_idx_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        nc_mqa_attention(d_q, d_k_ref, d_v_ref, d_idx_ref, topk, d_out_ref, d_split_o, d_split_ml,
                         total_toks - T_tile, T_tile, n_heads, head_dim, nullptr, nullptr, kt, false);
        const int max_resolve_t = std::max(1, resident_cap / topk);
        for (int t0 = 0; t0 < T_tile; t0 += max_resolve_t) {
            const int tc = std::min(max_resolve_t, T_tile - t0);
            int32_t* tidx = d_idx_st + (size_t)t0 * topk;
            nc_kv_stream_resolve(st.map, d_k_st, d_v_st, tidx, tc * topk, rb, nullptr);
            nc_mqa_attention(d_q + (size_t)t0 * n_heads * head_dim, d_k_st, d_v_st, tidx, topk,
                             d_out_st + (size_t)t0 * n_heads * head_dim, d_split_o, d_split_ml,
                             total_toks - T_tile + t0, tc, n_heads, head_dim, nullptr, nullptr, kt, false);
        }
        cudaDeviceSynchronize();
        const NcKvStreamCounters c3 = nc_kv_stream_read_counters(st.map, 0);

        std::vector<uint16_t> o_ref_t(h_q.size()), o_st_t(h_q.size());
        cudaMemcpy(o_ref_t.data(), d_out_ref, o_ref_t.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_st_t.data(),  d_out_st,  o_st_t.size() * 2,  cudaMemcpyDeviceToHost);
        float max_dt = 0.0f;
        for (size_t i = 0; i < o_ref_t.size(); ++i) {
            max_dt = std::max(max_dt, std::fabs(bf16_to_f32(o_ref_t[i]) - bf16_to_f32(o_st_t[i])));
        }

        const bool pass_kt = (max_d1 == 0.0f && max_dt <= 5e-4f && !c3.overflow && c1.misses > 0 && c2.misses == c1.misses);
        std::printf("[%s] kv_stream_parity (%s): d1=%.1e dt=%.1e misses=%llu->%llu->%llu overflow=%d\n",
                    pass_kt ? "PASS" : "FAIL", nc_kv_type_name(kt), max_d1, max_dt,
                    (unsigned long long)c1.misses, (unsigned long long)c2.misses, (unsigned long long)c3.misses,
                    (int)c3.overflow);
        ok &= pass_kt;

        cudaFree(st.map.pos_to_slot); cudaFree(st.map.slot_to_pos);
        cudaFree(st.map.slot_stamp);  cudaFree(st.map.slot_ref);
        cudaFree(st.map.miss_pos);    cudaFree(st.map.miss_slot);
        cudaFree(st.map.ctl);
        cudaFree(st.d_host_k_table);  cudaFree(st.d_host_v_table);
        cudaFree(d_k_ref); cudaFree(d_v_ref); cudaFree(d_k_st); cudaFree(d_v_st);
    }

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q);
    cudaFree(d_out_ref); cudaFree(d_out_st);
    cudaFree(d_split_o); cudaFree(d_split_ml);
    cudaFree(d_idx_ref); cudaFree(d_idx_st);
    return ok;
}

static bool test_kv_stream_elastic_growth() {
    const uint64_t gran = nc_vmm_granularity(0);
    cudaDeviceProp prop{};
    if (gran == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] kv_stream_elastic_growth: VMM or canMapHostMemory unsupported\n");
        return true;
    }

    const int max_ctx      = 20480;
    const int resident_cap = 8192;
    const int init_tok     = 4096;
    const int head_dim     = 256;
    const int idx_dim      = 128;
    const size_t rb        = nc_kv_row_bytes(head_dim, NcKvType::BF16);
    const size_t idx_rb    = (size_t)idx_dim * sizeof(__nv_bfloat16);
    const int max_chunks   = (max_ctx + kNcKvHostChunkTokens - 1) / kNcKvHostChunkTokens;

    NcVmmRange k_vmm, v_vmm, idx_vmm, exp_vmm;
    if (!k_vmm.reserve(0, (uint64_t)resident_cap * rb) ||
        !v_vmm.reserve(0, (uint64_t)resident_cap * rb) ||
        !idx_vmm.reserve(0, (uint64_t)max_ctx * idx_rb) ||
        !exp_vmm.reserve(0, 8ull * gran)) {
        std::printf("[FAIL] kv_stream_elastic_growth: VMM reserve failed\n");
        return false;
    }
    if (!exp_vmm.map_range(0, exp_vmm.chunks(), [&]() { return nc_vmm_chunk_new(0, gran); })) {
        std::printf("[FAIL] kv_stream_elastic_growth: exp_vmm map failed\n");
        return false;
    }

    auto chunks_for = [&](int tok, size_t row_b) -> int64_t {
        return (int64_t)(((uint64_t)tok * row_b + gran - 1) / gran);
    };
    auto map_to = [&](int tok) -> bool {
        const int kv_tok = std::min(tok, resident_cap);
        auto take = [&]() -> uint64_t {
            const int64_t n = exp_vmm.mapped_prefix();
            if (n > 0) return exp_vmm.unmap(n - 1);
            return nc_vmm_chunk_new(0, gran);
        };
        return k_vmm.map_range(0, chunks_for(kv_tok, rb), take) &&
               v_vmm.map_range(0, chunks_for(kv_tok, rb), take) &&
               idx_vmm.map_range(0, chunks_for(tok, idx_rb), take);
    };

    NcKvStreamState st;
    st.row_bytes = rb;
    st.map.max_ctx = max_ctx;
    st.map.resident_cap = resident_cap;
    st.map.max_chunks = max_chunks;
    cudaMalloc(&st.map.pos_to_slot, (size_t)max_ctx * sizeof(int32_t));
    cudaMalloc(&st.map.slot_to_pos, (size_t)resident_cap * sizeof(int32_t));
    cudaMalloc(&st.map.slot_stamp, (size_t)resident_cap * sizeof(int32_t));
    cudaMalloc(&st.map.slot_ref, (size_t)resident_cap * sizeof(int32_t));
    cudaMalloc(&st.map.miss_pos, (size_t)resident_cap * sizeof(int32_t));
    cudaMalloc(&st.map.miss_slot, (size_t)resident_cap * sizeof(int32_t));
    cudaMalloc(&st.map.ctl, (size_t)kNcKvCtlInts * sizeof(int32_t));
    cudaMalloc(&st.d_host_k_table, (size_t)max_chunks * sizeof(uint8_t*));
    cudaMalloc(&st.d_host_v_table, (size_t)max_chunks * sizeof(uint8_t*));
    cudaMemset(st.d_host_k_table, 0, (size_t)max_chunks * sizeof(uint8_t*));
    cudaMemset(st.d_host_v_table, 0, (size_t)max_chunks * sizeof(uint8_t*));
    st.map.d_host_k_chunks = st.d_host_k_table;
    st.map.d_host_v_chunks = st.d_host_v_table;
    st.host_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.host_v_ptrs.assign((size_t)max_chunks, nullptr);
    st.dev_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.dev_v_ptrs.assign((size_t)max_chunks, nullptr);

    auto ensure_host = [&](int need_tok) -> bool {
        const int target_c = std::min(max_chunks, (need_tok + kNcKvHostChunkTokens - 1) / kNcKvHostChunkTokens);
        const size_t cb = (size_t)kNcKvHostChunkTokens * rb;
        for (int c = st.allocated_chunks; c < target_c; ++c) {
            void *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
            if (cudaHostAlloc(&hk, cb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
            if (cudaHostAlloc(&hv, cb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) { cudaFreeHost(hk); return false; }
            cudaHostGetDevicePointer(&dk, hk, 0);
            cudaHostGetDevicePointer(&dv, hv, 0);
            st.host_k_ptrs[(size_t)c] = hk;
            st.host_v_ptrs[(size_t)c] = hv;
            st.dev_k_ptrs[(size_t)c] = static_cast<uint8_t*>(dk);
            st.dev_v_ptrs[(size_t)c] = static_cast<uint8_t*>(dv);
            st.allocated_chunks = c + 1;
        }
        cudaMemcpy(st.d_host_k_table, st.dev_k_ptrs.data(), (size_t)st.allocated_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
        cudaMemcpy(st.d_host_v_table, st.dev_v_ptrs.data(), (size_t)st.allocated_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
        return true;
    };

    bool ok = map_to(init_tok) && ensure_host(init_tok);
    const uint64_t kv_init_bytes = k_vmm.mapped_bytes();
    st.active_slots = init_tok;
    nc_kv_stream_reset(st.map, init_tok, nullptr);

    __nv_bfloat16 *d_k_in = nullptr, *d_v_in = nullptr;
    int32_t* d_idx = nullptr;
    cudaMalloc(&d_k_in, (size_t)1024 * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc(&d_v_in, (size_t)1024 * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc(&d_idx, (size_t)2048 * sizeof(int32_t));
    std::vector<uint16_t> h_row((size_t)1024 * head_dim, f32_to_bf16(0.25f));
    cudaMemcpy(d_k_in, h_row.data(), h_row.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_row.data(), h_row.size() * 2, cudaMemcpyHostToDevice);

    // Phase 1: grow 4K -> 8K (all resident, 0 misses)
    for (int p = 0; p < 4096; p += 1024) {
        nc_kv_cache_append_streamed(d_k_in, d_v_in, k_vmm.base(), v_vmm.base(), st.map, p, 1024, head_dim, nullptr, NcKvType::BF16);
    }
    ok &= map_to(8192) && ensure_host(8192);
    st.active_slots = 8192;
    nc_kv_stream_set_active_slots(st.map.ctl, 8192, nullptr);
    for (int p = 4096; p < 8192; p += 1024) {
        nc_kv_cache_append_streamed(d_k_in, d_v_in, k_vmm.base(), v_vmm.base(), st.map, p, 1024, head_dim, nullptr, NcKvType::BF16);
    }
    std::vector<int32_t> h_idx(2048);
    for (int i = 0; i < 2048; ++i) h_idx[i] = i * 4;
    cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice);
    nc_kv_stream_resolve(st.map, k_vmm.base(), v_vmm.base(), d_idx, 2048, rb, nullptr);
    cudaDeviceSynchronize();
    const NcKvStreamCounters c_p1 = nc_kv_stream_read_counters(st.map, 0);
    const uint64_t kv_cap_bytes = k_vmm.mapped_bytes();

    // Phase 2: grow to 20480 -> k_vmm/v_vmm must stay capped at resident_cap (8192), idx_vmm & host chunks grow!
    ok &= map_to(20480) && ensure_host(20480);
    for (int p = 8192; p < 20480; p += 1024) {
        nc_kv_cache_append_streamed(d_k_in, d_v_in, k_vmm.base(), v_vmm.base(), st.map, p, 1024, head_dim, nullptr, NcKvType::BF16);
    }
    const bool kv_stayed_capped = (k_vmm.mapped_bytes() == kv_cap_bytes) && (v_vmm.mapped_bytes() == kv_cap_bytes);
    const bool idx_grew         = (idx_vmm.mapped_bytes() >= (uint64_t)max_ctx * idx_rb);
    const bool host_grew        = (st.allocated_chunks == max_chunks);

    for (int i = 0; i < 2048; ++i) h_idx[i] = i * 10;
    cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice);
    nc_kv_stream_resolve(st.map, k_vmm.base(), v_vmm.base(), d_idx, 2048, rb, nullptr);
    cudaDeviceSynchronize();
    const NcKvStreamCounters c_p2 = nc_kv_stream_read_counters(st.map, 0);

    // Shrink back to init_tok and return VMM handles to exp_vmm + free extra host chunks
    std::vector<uint64_t> freed;
    auto shrink_one = [&](NcVmmRange& r, size_t row_b, int keep_tok) {
        const int64_t keep = chunks_for(keep_tok, row_b);
        for (int64_t c = r.chunks() - 1; c >= keep; --c) {
            uint64_t h = r.unmap(c);
            if (h != 0) freed.push_back(h);
        }
    };
    shrink_one(k_vmm, rb, init_tok);
    shrink_one(v_vmm, rb, init_tok);
    shrink_one(idx_vmm, idx_rb, init_tok);
    size_t fi = 0;
    const int64_t cur_exp = exp_vmm.mapped_prefix();
    exp_vmm.map_range(cur_exp, std::min<int64_t>(exp_vmm.chunks(), cur_exp + (int64_t)freed.size()),
                      [&]() -> uint64_t { return (fi < freed.size()) ? freed[fi++] : 0; });
    for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
    st.free_host_chunks_from(1);
    nc_kv_stream_reset(st.map, init_tok, nullptr);
    cudaDeviceSynchronize();

    const bool shrunk_ok = (k_vmm.mapped_bytes() == kv_init_bytes) && (st.allocated_chunks == 1);
    ok &= (c_p1.misses == 0) && kv_stayed_capped && idx_grew && host_grew && (c_p2.misses > 0) && !c_p2.overflow && shrunk_ok;
    std::printf("[%s] kv_stream_elastic_growth: p1_misses=%llu p2_misses=%llu capped=%d idx_grew=%d host_grew=%d shrunk=%d\n",
                ok ? "PASS" : "FAIL", (unsigned long long)c_p1.misses, (unsigned long long)c_p2.misses,
                (int)kv_stayed_capped, (int)idx_grew, (int)host_grew, (int)shrunk_ok);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_idx);
    cudaFree(st.map.pos_to_slot); cudaFree(st.map.slot_to_pos);
    cudaFree(st.map.slot_stamp);  cudaFree(st.map.slot_ref);
    cudaFree(st.map.miss_pos);    cudaFree(st.map.miss_slot);
    cudaFree(st.map.ctl);
    cudaFree(st.d_host_k_table);  cudaFree(st.d_host_v_table);
    return ok;
}

static bool test_kv_stream_cuda_graph() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] kv_stream_cuda_graph: canMapHostMemory=0\n");
        return true;
    }

    const int max_ctx      = 8192;
    const int resident_cap = 4096;
    const int topk         = 2048;
    const int head_dim     = 256;
    const int n_heads      = 16;
    const size_t rb        = nc_kv_row_bytes(head_dim, NcKvType::BF16);
    const int max_chunks   = 2;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    void *d_k_ref = nullptr, *d_v_ref = nullptr, *d_k_st = nullptr, *d_v_st = nullptr;
    __nv_bfloat16 *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_out_ref = nullptr, *d_out_st = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;
    int32_t *d_idx_ref = nullptr, *d_idx_st = nullptr, *d_pos = nullptr;
    cudaMalloc(&d_k_ref, (size_t)max_ctx * rb);
    cudaMalloc(&d_v_ref, (size_t)max_ctx * rb);
    cudaMalloc(&d_k_st, (size_t)resident_cap * rb);
    cudaMalloc(&d_v_st, (size_t)resident_cap * rb);
    cudaMalloc(&d_k_in, (size_t)512 * head_dim * 2);
    cudaMalloc(&d_v_in, (size_t)512 * head_dim * 2);
    cudaMalloc(&d_q, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_out_ref, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_out_st, (size_t)n_heads * head_dim * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * 4);
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * 4);
    cudaMalloc(&d_idx_ref, (size_t)topk * 4);
    cudaMalloc(&d_idx_st, (size_t)topk * 4);
    cudaMalloc(&d_pos, sizeof(int32_t));

    NcKvStreamState st;
    st.row_bytes = rb;
    st.map.max_ctx = max_ctx;
    st.map.resident_cap = resident_cap;
    st.map.max_chunks = max_chunks;
    cudaMalloc(&st.map.pos_to_slot, (size_t)max_ctx * 4);
    cudaMalloc(&st.map.slot_to_pos, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.slot_stamp, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.slot_ref, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.miss_pos, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.miss_slot, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.ctl, (size_t)kNcKvCtlInts * 4);
    cudaMalloc(&st.d_host_k_table, (size_t)max_chunks * sizeof(uint8_t*));
    cudaMalloc(&st.d_host_v_table, (size_t)max_chunks * sizeof(uint8_t*));
    st.map.d_host_k_chunks = st.d_host_k_table;
    st.map.d_host_v_chunks = st.d_host_v_table;
    st.host_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.host_v_ptrs.assign((size_t)max_chunks, nullptr);
    st.dev_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.dev_v_ptrs.assign((size_t)max_chunks, nullptr);
    for (int c = 0; c < max_chunks; ++c) {
        void *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
        cudaHostAlloc(&hk, (size_t)kNcKvHostChunkTokens * rb, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&hv, (size_t)kNcKvHostChunkTokens * rb, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostGetDevicePointer(&dk, hk, 0);
        cudaHostGetDevicePointer(&dv, hv, 0);
        st.host_k_ptrs[(size_t)c] = hk;
        st.host_v_ptrs[(size_t)c] = hv;
        st.dev_k_ptrs[(size_t)c] = static_cast<uint8_t*>(dk);
        st.dev_v_ptrs[(size_t)c] = static_cast<uint8_t*>(dv);
        st.allocated_chunks = c + 1;
    }
    cudaMemcpy(st.d_host_k_table, st.dev_k_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_host_v_table, st.dev_v_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
    nc_kv_stream_reset(st.map, resident_cap, stream);

    std::mt19937 rng(9911);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<uint16_t> h_kv((size_t)512 * head_dim);
    for (int p = 0; p < 6000; p += 512) {
        const int tc = std::min(512, 6000 - p);
        for (size_t i = 0; i < (size_t)tc * head_dim; ++i) h_kv[i] = f32_to_bf16(nd(rng));
        cudaMemcpyAsync(d_k_in, h_kv.data(), (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_v_in, h_kv.data(), (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice, stream);
        nc_kv_cache_append(d_k_in, d_v_in, d_k_ref, d_v_ref, p, tc, head_dim, stream, NcKvType::BF16);
        nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, p, tc, head_dim, stream, NcKvType::BF16);
    }
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(nd(rng));
    cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    // Capture T=1 decode step into a CUDA Graph
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (ce == cudaSuccess) {
        nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, 0, 1, head_dim, stream, NcKvType::BF16, d_pos);
        nc_kv_stream_resolve(st.map, d_k_st, d_v_st, d_idx_st, topk, rb, stream);
        nc_mqa_attention(d_q, d_k_st, d_v_st, d_idx_st, topk, d_out_st, d_split_o, d_split_ml,
                         0, 1, n_heads, head_dim, stream, nullptr, NcKvType::BF16, false, d_pos);
        ce = cudaStreamEndCapture(stream, &graph);
    }
    bool ok = (ce == cudaSuccess && graph != nullptr && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

    float max_err = 0.0f;
    if (ok) {
        for (int step = 0; step < 4; ++step) {
            const int pos = 6000 + step;
            for (int d = 0; d < head_dim; ++d) h_kv[d] = f32_to_bf16(nd(rng));
            std::vector<int32_t> h_idx(topk);
            for (int j = 0; j < topk; ++j) h_idx[j] = (j * 3 + step * 701) % (pos + 1);
            h_idx[0] = pos;  // ensure newly appended token is attended
            cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_k_in, h_kv.data(), (size_t)head_dim * 2, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_v_in, h_kv.data(), (size_t)head_dim * 2, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_idx_st,  h_idx.data(), (size_t)topk * 4, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_idx_ref, h_idx.data(), (size_t)topk * 4, cudaMemcpyHostToDevice, stream);

            nc_kv_cache_append(d_k_in, d_v_in, d_k_ref, d_v_ref, pos, 1, head_dim, stream, NcKvType::BF16);
            nc_mqa_attention(d_q, d_k_ref, d_v_ref, d_idx_ref, topk, d_out_ref, d_split_o, d_split_ml,
                             pos, 1, n_heads, head_dim, stream, nullptr, NcKvType::BF16, false);

            if (cudaGraphLaunch(exec, stream) != cudaSuccess) { ok = false; break; }
            cudaStreamSynchronize(stream);

            std::vector<uint16_t> o_ref((size_t)n_heads * head_dim), o_st((size_t)n_heads * head_dim);
            cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(o_st.data(),  d_out_st,  o_st.size() * 2,  cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < o_ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_st[i])));
            }
        }
    }
    const NcKvStreamCounters cs = nc_kv_stream_read_counters(st.map, 0);
    ok &= (max_err == 0.0f && !cs.overflow && cs.calls == 4);
    std::printf("[%s] kv_stream_cuda_graph: max_err=%.1e calls=%llu misses=%llu overflow=%d\n",
                ok ? "PASS" : "FAIL", max_err, (unsigned long long)cs.calls,
                (unsigned long long)cs.misses, (int)cs.overflow);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_k_ref); cudaFree(d_v_ref); cudaFree(d_k_st); cudaFree(d_v_st);
    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out_st);
    cudaFree(d_split_o); cudaFree(d_split_ml); cudaFree(d_idx_ref); cudaFree(d_idx_st); cudaFree(d_pos);
    cudaFree(st.map.pos_to_slot); cudaFree(st.map.slot_to_pos);
    cudaFree(st.map.slot_stamp);  cudaFree(st.map.slot_ref);
    cudaFree(st.map.miss_pos);    cudaFree(st.map.miss_slot);
    cudaFree(st.map.ctl);
    cudaFree(st.d_host_k_table);  cudaFree(st.d_host_v_table);
    return ok;
}

static bool test_kv_stream_optimistic_and_rewind() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] kv_stream_optimistic_and_rewind: canMapHostMemory=0\n");
        return true;
    }

    const int max_ctx      = 12288;
    const int resident_cap = 4096;
    const int topk         = 2048;
    const int head_dim     = 256;
    const int n_heads      = 16;
    const int total_toks   = 10000;
    const int T_opt        = 16;  // > 8 (TC prefill threshold) and > max_resolve_t (2)
    const size_t rb        = nc_kv_row_bytes(head_dim, NcKvType::BF16);
    const int max_chunks   = (max_ctx + kNcKvHostChunkTokens - 1) / kNcKvHostChunkTokens;

    std::mt19937 rng(8823);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_k((size_t)total_toks * head_dim), h_v((size_t)total_toks * head_dim);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = f32_to_bf16(nd(rng));
        h_v[i] = f32_to_bf16(nd(rng));
    }
    std::vector<uint16_t> h_q((size_t)T_opt * n_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(nd(rng));

    void *d_k_ref = nullptr, *d_v_ref = nullptr, *d_k_st = nullptr, *d_v_st = nullptr;
    __nv_bfloat16 *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_out_ref = nullptr, *d_out_st = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;
    int32_t *d_idx_ref = nullptr, *d_idx_st = nullptr;
    cudaMalloc(&d_k_ref, (size_t)max_ctx * rb);
    cudaMalloc(&d_v_ref, (size_t)max_ctx * rb);
    cudaMalloc(&d_k_st, (size_t)resident_cap * rb);
    cudaMalloc(&d_v_st, (size_t)resident_cap * rb);
    cudaMalloc(&d_k_in, (size_t)512 * head_dim * 2);
    cudaMalloc(&d_v_in, (size_t)512 * head_dim * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_out_ref, h_q.size() * 2);
    cudaMalloc(&d_out_st, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)T_opt * n_heads * 32 * head_dim * 4);
    cudaMalloc(&d_split_ml, (size_t)T_opt * n_heads * 32 * 2 * 4);
    cudaMalloc(&d_idx_ref, (size_t)T_opt * topk * 4);
    cudaMalloc(&d_idx_st, (size_t)T_opt * topk * 4);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);

    NcKvStreamState st;
    st.row_bytes = rb;
    st.map.max_ctx = max_ctx;
    st.map.resident_cap = resident_cap;
    st.map.max_chunks = max_chunks;
    cudaMalloc(&st.map.pos_to_slot, (size_t)max_ctx * 4);
    cudaMalloc(&st.map.slot_to_pos, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.slot_stamp, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.slot_ref, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.miss_pos, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.miss_slot, (size_t)resident_cap * 4);
    cudaMalloc(&st.map.ctl, (size_t)kNcKvCtlInts * 4);
    cudaMalloc(&st.d_host_k_table, (size_t)max_chunks * sizeof(uint8_t*));
    cudaMalloc(&st.d_host_v_table, (size_t)max_chunks * sizeof(uint8_t*));
    st.map.d_host_k_chunks = st.d_host_k_table;
    st.map.d_host_v_chunks = st.d_host_v_table;
    st.host_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.host_v_ptrs.assign((size_t)max_chunks, nullptr);
    st.host_chunk_mmap.assign((size_t)max_chunks, 0u);
    st.dev_k_ptrs.assign((size_t)max_chunks, nullptr);
    st.dev_v_ptrs.assign((size_t)max_chunks, nullptr);
    for (int c = 0; c < max_chunks; ++c) {
        void *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
        cudaHostAlloc(&hk, (size_t)kNcKvHostChunkTokens * rb, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&hv, (size_t)kNcKvHostChunkTokens * rb, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostGetDevicePointer(&dk, hk, 0);
        cudaHostGetDevicePointer(&dv, hv, 0);
        st.host_k_ptrs[(size_t)c] = hk;
        st.host_v_ptrs[(size_t)c] = hv;
        st.dev_k_ptrs[(size_t)c] = static_cast<uint8_t*>(dk);
        st.dev_v_ptrs[(size_t)c] = static_cast<uint8_t*>(dv);
        st.allocated_chunks = c + 1;
    }
    cudaMemcpy(st.d_host_k_table, st.dev_k_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(st.d_host_v_table, st.dev_v_ptrs.data(), (size_t)max_chunks * sizeof(uint8_t*), cudaMemcpyHostToDevice);
    st.active_slots = resident_cap;
    nc_kv_stream_reset(st.map, resident_cap, nullptr);

    for (int p = 0; p < total_toks; p += 512) {
        const int tc = std::min(512, total_toks - p);
        cudaMemcpy(d_k_in, h_k.data() + (size_t)p * head_dim, (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v_in, h_v.data() + (size_t)p * head_dim, (size_t)tc * head_dim * 2, cudaMemcpyHostToDevice);
        nc_kv_cache_append(d_k_in, d_v_in, d_k_ref, d_v_ref, p, tc, head_dim, nullptr, NcKvType::BF16);
        nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, p, tc, head_dim, nullptr, NcKvType::BF16);
    }

    // 1) Optimistic T=16 resolve with overlapping working set (~3000 unique keys <= 4096): must succeed!
    std::vector<int32_t> h_idx_fit((size_t)T_opt * topk);
    for (int t = 0; t < T_opt; ++t) {
        for (int j = 0; j < topk; ++j) {
            h_idx_fit[(size_t)t * topk + j] = 6000 + ((j + t * 64) % 3000);
        }
    }
    cudaMemcpy(d_idx_ref, h_idx_fit.data(), h_idx_fit.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx_st,  h_idx_fit.data(), h_idx_fit.size() * 4, cudaMemcpyHostToDevice);
    const bool fit_ok = nc_kv_stream_try_resolve(st.map, d_k_st, d_v_st, d_idx_st, T_opt * topk, rb, nullptr);
    nc_mqa_attention(d_q, d_k_ref, d_v_ref, d_idx_ref, topk, d_out_ref, d_split_o, d_split_ml,
                     total_toks - T_opt, T_opt, n_heads, head_dim, nullptr, nullptr, NcKvType::BF16, true);
    nc_mqa_attention(d_q, d_k_st, d_v_st, d_idx_st, topk, d_out_st, d_split_o, d_split_ml,
                     total_toks - T_opt, T_opt, n_heads, head_dim, nullptr, nullptr, NcKvType::BF16, true);
    cudaDeviceSynchronize();
    std::vector<uint16_t> o_ref(h_q.size()), o_st(h_q.size());
    cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o_st.data(),  d_out_st,  o_st.size() * 2,  cudaMemcpyDeviceToHost);
    float err_fit = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        err_fit = std::max(err_fit, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_st[i])));
    }

    // 2) Counter reset preserves residency (re-resolving same keys must incur 0 misses)
    nc_kv_stream_reset_counters(st.map.ctl, nullptr);
    cudaMemcpy(d_idx_st, h_idx_fit.data(), h_idx_fit.size() * 4, cudaMemcpyHostToDevice);
    const bool re_ok = nc_kv_stream_try_resolve(st.map, d_k_st, d_v_st, d_idx_st, T_opt * topk, rb, nullptr);
    const NcKvStreamCounters c_re = nc_kv_stream_read_counters(st.map, 0);

    // 3) Optimistic T=16 resolve with >4096 unique keys: must return false and leave idx_buf untouched!
    std::vector<int32_t> h_idx_ovf((size_t)T_opt * topk);
    for (int t = 0; t < T_opt; ++t) {
        for (int j = 0; j < topk; ++j) {
            h_idx_ovf[(size_t)t * topk + j] = (t * 500 + j) % total_toks;
        }
    }
    cudaMemcpy(d_idx_st, h_idx_ovf.data(), h_idx_ovf.size() * 4, cudaMemcpyHostToDevice);
    const bool ovf_ret = nc_kv_stream_try_resolve(st.map, d_k_st, d_v_st, d_idx_st, T_opt * topk, rb, nullptr);
    std::vector<int32_t> h_idx_after(h_idx_ovf.size());
    cudaMemcpy(h_idx_after.data(), d_idx_st, h_idx_after.size() * 4, cudaMemcpyDeviceToHost);
    const bool idx_untouched = (h_idx_after == h_idx_ovf);
    const NcKvStreamCounters c_ovf = nc_kv_stream_read_counters(st.map, 0);

    // 4) Rewind below dsa_topk after evicting [0..2047): re-hydrate [0..500) + append [500..515] + dense attention
    nc_kv_stream_reset(st.map, resident_cap, nullptr);
    cudaMemcpy(d_k_st, st.host_k_ptrs[0], (size_t)500 * rb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_st, st.host_v_ptrs[0], (size_t)500 * rb, cudaMemcpyHostToDevice);
    nc_kv_stream_mark_identity(st.map, 500, nullptr);
    cudaMemcpy(d_k_in, h_k.data() + (size_t)500 * head_dim, (size_t)16 * head_dim * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data() + (size_t)500 * head_dim, (size_t)16 * head_dim * 2, cudaMemcpyHostToDevice);
    nc_kv_cache_append_streamed(d_k_in, d_v_in, d_k_st, d_v_st, st.map, 500, 16, head_dim, nullptr, NcKvType::BF16);
    nc_mqa_attention(d_q, d_k_ref, d_v_ref, nullptr, topk, d_out_ref, d_split_o, d_split_ml,
                     500, 16, n_heads, head_dim, nullptr, nullptr, NcKvType::BF16, false);
    nc_mqa_attention(d_q, d_k_st, d_v_st, nullptr, topk, d_out_st, d_split_o, d_split_ml,
                     500, 16, n_heads, head_dim, nullptr, nullptr, NcKvType::BF16, false);
    cudaDeviceSynchronize();
    cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o_st.data(),  d_out_st,  o_st.size() * 2,  cudaMemcpyDeviceToHost);
    float err_rewind = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        err_rewind = std::max(err_rewind, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_st[i])));
    }

    const bool ok = fit_ok && (err_fit <= 5e-4f) && re_ok && (c_re.misses == 0) &&
                    !ovf_ret && idx_untouched && !c_ovf.overflow && (err_rewind == 0.0f);
    std::printf("[%s] kv_stream_optimistic_and_rewind: fit=%d err_fit=%.1e re_miss=%llu ovf_ret=%d untouched=%d err_rewind=%.1e\n",
                ok ? "PASS" : "FAIL", (int)fit_ok, err_fit, (unsigned long long)c_re.misses,
                (int)ovf_ret, (int)idx_untouched, err_rewind);

    cudaFree(d_k_ref); cudaFree(d_v_ref); cudaFree(d_k_st); cudaFree(d_v_st);
    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out_st);
    cudaFree(d_split_o); cudaFree(d_split_ml); cudaFree(d_idx_ref); cudaFree(d_idx_st);
    cudaFree(st.map.pos_to_slot); cudaFree(st.map.slot_to_pos);
    cudaFree(st.map.slot_stamp);  cudaFree(st.map.slot_ref);
    cudaFree(st.map.miss_pos);    cudaFree(st.map.miss_slot);
    cudaFree(st.map.ctl);
    cudaFree(st.d_host_k_table);  cudaFree(st.d_host_v_table);
    return ok;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1 && std::string(argv[1]) == "--q8-cpu-only") {
        bool ok = test_q8_kquant_avx1_parity();
        std::printf("Q8 CPU UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    bool ok = true;
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_q8_kquant_avx1_parity();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_t1_fused_parity();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_kquant_linear_m8_and_fallback();
    ok &= test_q8_0_moe_tc_grouped_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_parallel_for_exception_safety();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_decode_serve_path();
    ok &= test_prefill_borrow_planner();
    ok &= test_global_expert_pool_planner();
    ok &= test_kquant_moe_tc_grouped_parity();
    ok &= test_dsa_cuda_graph_device_pos();
    ok &= test_milestone4_fused_and_qil();
    ok &= test_milestone5_gdp_inplace_and_fast_topk();
    ok &= test_milestone6_draft_policy();
    ok &= test_dflash2_spec_sampling();
    ok &= test_kv_stream_parity();
    ok &= test_kv_stream_elastic_growth();
    ok &= test_kv_stream_cuda_graph();
    ok &= test_kv_stream_optimistic_and_rewind();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
