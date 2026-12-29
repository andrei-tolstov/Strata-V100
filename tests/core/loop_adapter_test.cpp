// tests/core/loop_adapter_test.cpp - CPU & CUDA unit tests for Qwen4 Loop Adapter, Adaptive Early-Exit,
// and bit-exact commit_p1 multi-token GDN kernels.
#include "strata/core/geometry.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check_near(const char* name, float got, float want, float tol) {
    if (!std::isfinite(got) || std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL %s: got %.6f, want %.6f (tol %.6f)\n", name, got, want, tol);
        ++g_fail;
    }
}

void check_eq_int(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", name, got, want);
        ++g_fail;
    }
}

void check_eq_u64(const char* name, uint64_t got, uint64_t want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %llu, want %llu\n", name, (unsigned long long) got,
                     (unsigned long long) want);
        ++g_fail;
    }
}

void check_eq_bool(const char* name, bool got, bool want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", name, (int) got, (int) want);
        ++g_fail;
    }
}

bool has_cuda_device() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void test_hc_syndrome_identities() {
    using namespace strata::kernels;
    constexpr int64_t H = 4, D = 16;

    // 1. Identical streams -> syndrome == 0.0
    std::vector<float> identical((size_t) (H * D));
    for (int64_t c = 0; c < H; ++c)
        for (int64_t j = 0; j < D; ++j) identical[(size_t) (c * D + j)] = (float) (j + 1) * 0.25f;
    check_near("syndrome_identical", loop_compute_hc_syndrome_cpu(identical.data(), H, D), 0.0f, 1e-5f);

    // 2. 4 mutually orthogonal unit streams -> syndrome == 3.0
    std::vector<float> ortho((size_t) (H * D), 0.0f);
    for (int64_t c = 0; c < H; ++c) ortho[(size_t) (c * D + c)] = 1.0f;
    check_near("syndrome_ortho", loop_compute_hc_syndrome_cpu(ortho.data(), H, D), 3.0f, 1e-5f);

    // 3. Opposite pairs (+e0, -e0, +e1, -e1) -> sum u_a == 0 -> syndrome == 4.0
    std::vector<float> opp((size_t) (H * D), 0.0f);
    opp[0 * D + 0] = 2.0f;
    opp[1 * D + 0] = -3.0f;
    opp[2 * D + 1] = 5.0f;
    opp[3 * D + 1] = -7.0f;
    check_near("syndrome_opposite_pairs", loop_compute_hc_syndrome_cpu(opp.data(), H, D), 4.0f, 1e-5f);

    // 4. Scale invariance: multiplying each stream by distinct positive constants preserves syndrome
    std::vector<float> v1((size_t) (H * D)), v2((size_t) (H * D));
    const float scales[4] = {0.1f, 3.7f, 19.5f, 0.02f};
    for (int64_t c = 0; c < H; ++c) {
        for (int64_t j = 0; j < D; ++j) {
            const float val = std::sin((float) ((c + 1) * 7 + j * 3));
            v1[(size_t) (c * D + j)] = val;
            v2[(size_t) (c * D + j)] = val * scales[c];
        }
    }
    const float s1 = loop_compute_hc_syndrome_cpu(v1.data(), H, D);
    const float s2 = loop_compute_hc_syndrome_cpu(v2.data(), H, D);
    check_near("syndrome_scale_invariant", s1, s2, 1e-5f);
}

void test_think_and_sticky_close_gating() {
    using namespace strata::kernels;
    constexpr int32_t kStart = 248068;
    constexpr int32_t kEnd = 248069;

    // 1. Standard <think>...</think> gating for --loop-cd-thinking
    const int32_t toks[6] = {10, kStart, 42, 43, kEnd, 99};
    float om[6] = {};
    const bool s = loop_cd_fill_omega(toks, 6, 0.5f, true, kStart, kEnd, false, om);
    check_eq_bool("think_final_state", s, false);
    check_near("think_0", om[0], 0.0f, 1e-6f);
    check_near("think_1_start", om[1], 0.5f, 1e-6f);
    check_near("think_2", om[2], 0.5f, 1e-6f);
    check_near("think_3", om[3], 0.5f, 1e-6f);
    check_near("think_4_end", om[4], 0.0f, 1e-6f);
    check_near("think_5", om[5], 0.0f, 1e-6f);

    // 2. Speculative rollback check: advancing state only on n_keep=2 accepted tokens preserves <think>=true
    // even when rejected draft toks[4]=kEnd appeared in the window.
    const bool kept = loop_think_state_after(toks, 2, kStart, kEnd, false);
    check_eq_bool("think_accepted_only", kept, true);

    // 3. Sticky close (kLoopStickyClose) for strata_dual_coda_loop_v1: 0 before </think>, 1 from </think> onward
    float flags[6] = {};
    const bool sticky = loop_cd_fill_omega(toks, 6, 0.0f, false, kLoopStickyClose, kEnd, false, flags);
    check_eq_bool("sticky_final_state", sticky, true);
    check_near("sticky_0", flags[0], 0.0f, 1e-6f);
    check_near("sticky_1", flags[1], 0.0f, 1e-6f);
    check_near("sticky_2", flags[2], 0.0f, 1e-6f);
    check_near("sticky_3", flags[3], 0.0f, 1e-6f);
    check_near("sticky_4_end", flags[4], 1.0f, 1e-6f);
    check_near("sticky_5_after", flags[5], 1.0f, 1e-6f);
    // Accepted prefix [0..3] before rejected </think> at index 4 must stay false
    check_eq_bool("sticky_accepted_only", loop_think_state_after(toks, 4, kLoopStickyClose, kEnd, false), false);
}

void test_adaptive_stats_and_predicates() {
    using namespace strata::kernels;
    loop_adaptive_reset_stats();
    loop_adaptive_record(1);
    loop_adaptive_record(1);
    loop_adaptive_record(2);
    loop_adaptive_record(3);
    const auto st = loop_adaptive_stats();
    check_eq_u64("stats_p1", st.p1, 2);
    check_eq_u64("stats_p2", st.p2, 1);
    check_eq_u64("stats_p3", st.p3, 1);
    check_eq_u64("stats_total", st.total(), 4);
    check_near("stats_avg", (float) st.avg_passes(), 1.75f, 1e-5f);
    loop_adaptive_reset_stats();
    check_eq_u64("stats_reset", loop_adaptive_stats().total(), 0);

    LoopAdapter la;
    la.is_loaded = true;
    la.num_passes = 3;
    la.cache_policy = LoopCachePolicy::kCommitP1;
    la.adaptive = true;
    la.adaptive_spec = false;
    check_eq_bool("adp_spec_off", la.uses_adaptive_spec(), false);
    check_eq_bool("adp_on", la.uses_adaptive(), true);
    la.adaptive_spec = true;
    check_eq_bool("adp_spec_on", la.uses_adaptive_spec(), true);
    la.adaptive = false;
    check_eq_bool("adp_spec_requires_adp", la.uses_adaptive_spec(), false);
}

// Write a minimal valid Open-Channel v4 safetensors + sidecar JSON fixture for GPU kernel testing.
bool write_synthetic_mlx_v4_fixture(const std::filesystem::path& st_path, const std::filesystem::path& js_path,
                                    int64_t hc, int64_t n_embd, int rank, int core_start, int core_end) {
    struct Entry {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<float> data;
    };
    const int64_t hc_dim = hc * n_embd;
    std::vector<Entry> entries;
    auto add = [&](const std::string& name, std::vector<int64_t> shape, float val) {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t) d;
        entries.push_back({name, std::move(shape), std::vector<float>(n, val)});
    };
    add("workspace_entry.norm_s.weight", {hc_dim}, 0.0f);
    add("workspace_entry.norm_a.weight", {hc_dim}, 0.0f);
    add("workspace_entry.entry_a_t", {2 * hc_dim, rank}, 0.01f);
    add("workspace_entry.entry_b_t", {rank, hc_dim}, 0.01f);
    for (int p = 1; p <= 2; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        add(pfx + "gs", {hc_dim}, 0.1f);
        add(pfx + "gm", {hc_dim}, 0.1f);
    }
    const int mix_layer = core_start;
    add("mixer." + std::to_string(mix_layer) + ".norm.weight", {hc_dim}, 0.0f);
    add("mixer." + std::to_string(mix_layer) + ".mix_a_t", {hc_dim, rank}, 0.01f);
    add("mixer." + std::to_string(mix_layer) + ".mix_b_t", {rank, hc_dim}, 0.01f);
    for (int p = 1; p <= 2; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".mixer." + std::to_string(mix_layer) + ".";
        add(pfx + "gamma", {hc_dim}, 0.05f);
        add(pfx + "dkappa", {hc_dim}, 0.0f);
    }

    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const size_t bytes = e.data.size() * sizeof(float);
        if (i > 0) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t k = 0; k < e.shape.size(); ++k) {
            if (k > 0) hdr += ",";
            hdr += std::to_string(e.shape[k]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    hdr += "}";

    std::ofstream sf(st_path, std::ios::binary);
    if (!sf) return false;
    const uint64_t hlen = (uint64_t) hdr.size();
    sf.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    sf.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& e : entries) {
        sf.write(reinterpret_cast<const char*>(e.data.data()), (std::streamsize) (e.data.size() * sizeof(float)));
    }
    if (!sf) return false;

    std::ofstream jf(js_path, std::ios::binary);
    if (!jf) return false;
    jf << "{\n"
       << "  \"core_start\": " << core_start << ",\n"
       << "  \"core_end\": " << core_end << ",\n"
       << "  \"t_max\": 3,\n"
       << "  \"mode\": \"gated_workspace\",\n"
       << "  \"delta_rms_match\": true,\n"
       << "  \"s_hat_mode\": \"rms_match\",\n"
       << "  \"cache_policy\": \"commit_p1\",\n"
       << "  \"syndrome_early_exit\": { \"enabled\": true, \"tau_p1\": 2.536153, \"tau_p2\": 2.607781 }\n"
       << "}\n";
    return (bool) jf;
}

void test_gpu_adapter_load_syndrome_and_masked_copy() {
    using namespace strata::kernels;
    const auto tmp = std::filesystem::temp_directory_path();
    const auto st_path = tmp / "strata_loop_adapter_test_fixture.safetensors";
    const auto js_path = tmp / "strata_loop_adapter_test_fixture.json";
    constexpr int64_t HC = 4, N = 32, NL = 8;
    constexpr int CS = 2, CE = 6, R = 4;

    if (!write_synthetic_mlx_v4_fixture(st_path, js_path, HC, N, R, CS, CE)) {
        std::fprintf(stderr, "FAIL fixture_write: unable to create temp safetensors/json\n");
        ++g_fail;
        return;
    }

    LoopModelDims dims{};
    dims.n_layers = NL;
    dims.n_embd = N;
    dims.hc = HC;
    dims.ssm_conv_channels = 256;
    dims.ssm_value_dim = 128;
    dims.ssm_v_heads = 2;
    dims.n_head = 2;
    dims.n_head_kv = 1;
    dims.head_dim = 64;
    dims.n_expert = 8;
    dims.n_ff = 64;

    // 1. Auto num_passes=0 with manifest adaptive=true must resolve to T=3 (H4 fix)
    {
        LoopLoadOptions opts;
        std::string sum, err;
        const bool ok = loop_adapter_load(st_path.string(), 0, 0.0f, dims, opts, sum, err);
        check_eq_bool("load_auto_manifest_ok", ok, true);
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
        if (ok) {
            const auto& la = loop_adapter();
            check_eq_int("load_auto_passes", la.num_passes, 3);
            check_eq_bool("load_auto_cp1", la.commit_p1(), true);
            check_eq_bool("load_auto_adaptive", la.uses_adaptive(), true);
            check_eq_bool("load_auto_adaptive_spec_off", la.uses_adaptive_spec(), false);
            check_eq_int("load_extra_gdn_slots_cp1", (int) loop_extra_gdn_slots(0, NL, 4), 0);
            check_eq_int("load_extra_qsa_slots_cp1", (int) loop_extra_qsa_slots(0, NL, 4), 0);
            const auto plan = build_loop_schedule(NL, 4, 0, NL);
            check_eq_int("plan_size_t3", (int) plan.size(), (int) (NL + 2 * (CE - CS)));
        }
    }
    const uint64_t hash_no_spec = loop_adapter().identity_hash();

    // 2. Fail-fast: adaptive_spec=true with adaptive_override=0 must fail
    {
        LoopLoadOptions opts;
        opts.adaptive_override = 0;
        opts.adaptive_spec = true;
        std::string sum, err;
        check_eq_bool("load_failfast_spec_no_adp",
                      loop_adapter_load(st_path.string(), 3, 0.0f, dims, opts, sum, err), false);
    }

    // 3. Load with adaptive_spec=true and verify identity_hash differs + real GPU kernels
    {
        LoopLoadOptions opts;
        opts.adaptive_spec = true;
        std::string sum, err;
        const bool ok = loop_adapter_load(st_path.string(), 0, 0.0f, dims, opts, sum, err);
        check_eq_bool("load_adaptive_spec_ok", ok, true);
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
        if (ok) {
            check_eq_bool("identity_hash_diff_spec", loop_adapter().identity_hash() != hash_no_spec, true);

            // 3a. GPU loop_hc_syndrome vs CPU reference on T=4 diverse rows
            constexpr int T = 4;
            constexpr size_t hc_dim = (size_t) (HC * N);
            std::vector<float> h_R((size_t) T * hc_dim, 0.0f);
            // Row 0: identical streams (syn == 0)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) h_R[0 * hc_dim + (size_t) (c * N + j)] = (float) (j + 1) * 0.25f;
            // Row 1: orthogonal streams (syn == 3)
            for (int64_t c = 0; c < HC; ++c) h_R[1 * hc_dim + (size_t) (c * N + c)] = 1.0f;
            // Row 2: opposite pairs (syn == 4)
            h_R[2 * hc_dim + 0 * N + 0] = 2.0f;
            h_R[2 * hc_dim + 1 * N + 0] = -3.0f;
            h_R[2 * hc_dim + 2 * N + 1] = 5.0f;
            h_R[2 * hc_dim + 3 * N + 1] = -7.0f;
            // Row 3: general pseudo-random values
            for (size_t i = 0; i < hc_dim; ++i) h_R[3 * hc_dim + i] = std::sin((float) (i * 13 + 5));

            float *d_R = nullptr, *d_R2 = nullptr, *d_syn = nullptr;
            uint8_t* d_mask = nullptr;
            cudaMalloc(&d_R, h_R.size() * sizeof(float));
            cudaMalloc(&d_R2, h_R.size() * sizeof(float));
            cudaMalloc(&d_syn, (size_t) T * sizeof(float));
            cudaMalloc(&d_mask, (size_t) T);
            cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice);
            loop_hc_syndrome(d_R, d_syn, T, nullptr);
            std::vector<float> h_syn((size_t) T, -1.0f);
            cudaMemcpy(h_syn.data(), d_syn, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost);
            for (int t = 0; t < T; ++t) {
                const float ref = loop_compute_hc_syndrome_cpu(h_R.data() + (size_t) t * hc_dim, HC, N);
                check_near(("gpu_syndrome_row_" + std::to_string(t)).c_str(), h_syn[(size_t) t], ref, 1e-4f);
            }

            // 3b. Real GPU loop_copy_masked_rows freeze/restore test across 3 passes
            std::vector<float> p1((size_t) T * hc_dim), p2((size_t) T * hc_dim), p3((size_t) T * hc_dim);
            for (int t = 0; t < T; ++t) {
                for (size_t j = 0; j < hc_dim; ++j) {
                    p1[(size_t) t * hc_dim + j] = 100.0f + (float) t + (float) j * 1e-3f;
                    p2[(size_t) t * hc_dim + j] = 200.0f + (float) t + (float) j * 1e-3f;
                    p3[(size_t) t * hc_dim + j] = 300.0f + (float) t + (float) j * 1e-3f;
                }
            }
            // Row 0 exits at p1, row 1 exits at p2, row 2 runs p3, row 3 exits at p1
            const uint8_t m_p1[T] = {1, 0, 0, 1};
            const uint8_t m_p2[T] = {0, 1, 0, 0};
            const uint8_t m_restore[T] = {1, 1, 0, 1};
            cudaMemset(d_R2, 0, h_R.size() * sizeof(float));
            // Pass 1 -> freeze rows 0, 3 into d_R2
            cudaMemcpy(d_R, p1.data(), p1.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask, m_p1, T, cudaMemcpyHostToDevice);
            loop_copy_masked_rows(d_R, d_R2, d_mask, T, nullptr);
            // Pass 2 -> freeze row 1 into d_R2
            cudaMemcpy(d_R, p2.data(), p2.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask, m_p2, T, cudaMemcpyHostToDevice);
            loop_copy_masked_rows(d_R, d_R2, d_mask, T, nullptr);
            // Pass 3 -> restore frozen rows {0, 1, 3} from d_R2 into d_R
            cudaMemcpy(d_R, p3.data(), p3.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask, m_restore, T, cudaMemcpyHostToDevice);
            loop_copy_masked_rows(d_R2, d_R, d_mask, T, nullptr);

            std::vector<float> got((size_t) T * hc_dim);
            cudaMemcpy(got.data(), d_R, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const float* want_rows[T] = {p1.data() + 0 * hc_dim, p2.data() + 1 * hc_dim, p3.data() + 2 * hc_dim,
                                         p1.data() + 3 * hc_dim};
            for (int t = 0; t < T; ++t) {
                const int cmp = std::memcmp(got.data() + (size_t) t * hc_dim, want_rows[t], hc_dim * sizeof(float));
                check_eq_int(("gpu_masked_copy_row_" + std::to_string(t)).c_str(), cmp, 0);
            }
            cudaFree(d_R);
            cudaFree(d_R2);
            cudaFree(d_syn);
            cudaFree(d_mask);
        }
    }

    loop_adapter_free();
    std::error_code ec;
    std::filesystem::remove(st_path, ec);
    std::filesystem::remove(js_path, ec);
}

// Verify bit-exact parity of gdn_conv_l2_multi(qkv_prev) + gdn_step_norm_cp1_multi (T=4)
// against sequential T=1 commit_p1 decode.
void test_gpu_gdn_commit_p1_exact_parity() {
    using namespace strata::kernels;
    constexpr int S = strata::core::kCompiledGeometry.ssm_state_size;
    constexpr int HK = 2, HV = 4, T = 4;
    constexpr int C = 2 * HK * S + HV * S;  // q | k | v
    constexpr int ZV = HV * S;
    constexpr float EPS = 1e-6f;
    const size_t st_elems = (size_t) S * HV * S;
    const size_t hist_elems = (size_t) C * 3;

    auto gen = [](size_t n, float seed, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + (float) i * 0.371f) * scale;
        return v;
    };
    const auto h_st0 = gen(st_elems, 0.1f, 0.05f);
    const auto h_hist0 = gen(hist_elems, 0.7f, 0.2f);
    const auto h_cw = gen((size_t) C * 4, 1.3f, 0.3f);
    const auto h_gamma = gen((size_t) S, 2.1f, 0.8f);
    const auto h_qkv_p0 = gen((size_t) T * C, 3.1f, 0.4f);
    const auto h_qkv_p1 = gen((size_t) T * C, 4.7f, 0.4f);
    const auto h_gate_p0 = gen((size_t) T * HV, 5.3f, 0.3f);
    const auto h_gate_p1 = gen((size_t) T * HV, 6.1f, 0.3f);
    const auto h_beta_p0 = gen((size_t) T * HV, 7.2f, 0.2f);
    const auto h_beta_p1 = gen((size_t) T * HV, 8.4f, 0.2f);
    const auto h_z_p0 = gen((size_t) T * ZV, 9.1f, 0.5f);
    const auto h_z_p1 = gen((size_t) T * ZV, 10.5f, 0.5f);

    // Clamp beta into (0, 1) and gate <= 0 like real GDN
    auto fix_gb = [](std::vector<float> g, std::vector<float> b) {
        for (float& v : g) v = -std::fabs(v) - 0.05f;
        for (float& v : b) v = 0.5f + 0.4f * v;
        return std::make_pair(g, b);
    };
    auto [gp0, bp0] = fix_gb(h_gate_p0, h_beta_p0);
    auto [gp1, bp1] = fix_gb(h_gate_p1, h_beta_p1);

    auto alloc_up = [](const std::vector<float>& h) {
        float* d = nullptr;
        cudaMalloc(&d, h.size() * sizeof(float));
        cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
        return d;
    };
    float* d_st_ref = alloc_up(h_st0);
    float* d_st_bat = alloc_up(h_st0);
    float* d_hist_ref = alloc_up(h_hist0);
    float* d_hist_bat = alloc_up(h_hist0);
    float* d_cw = alloc_up(h_cw);
    float* d_gamma = alloc_up(h_gamma);
    float* d_qkv_p0 = alloc_up(h_qkv_p0);
    float* d_qkv_p1 = alloc_up(h_qkv_p1);
    float* d_gp0 = alloc_up(gp0);
    float* d_gp1 = alloc_up(gp1);
    float* d_bp0 = alloc_up(bp0);
    float* d_bp1 = alloc_up(bp1);
    float* d_zp0 = alloc_up(h_z_p0);
    float* d_zp1 = alloc_up(h_z_p1);

    float *d_hp0_ref = nullptr, *d_hp1_ref = nullptr, *d_hp0_bat = nullptr, *d_hp1_bat = nullptr;
    float *d_y_ref = nullptr, *d_y_bat = nullptr, *d_y_tmp = nullptr;
    int32_t* d_one = nullptr;
    cudaMalloc(&d_hp0_ref, (size_t) T * C * sizeof(float));
    cudaMalloc(&d_hp1_ref, (size_t) T * C * sizeof(float));
    cudaMalloc(&d_hp0_bat, (size_t) T * C * sizeof(float));
    cudaMalloc(&d_hp1_bat, (size_t) T * C * sizeof(float));
    cudaMalloc(&d_y_ref, (size_t) T * ZV * sizeof(float));
    cudaMalloc(&d_y_bat, (size_t) T * ZV * sizeof(float));
    cudaMalloc(&d_y_tmp, (size_t) ZV * sizeof(float));
    cudaMalloc(&d_one, sizeof(int32_t));
    const int32_t one = 1;
    cudaMemcpy(d_one, &one, sizeof(int32_t), cudaMemcpyHostToDevice);

    // Sequential T=1 reference: for each token t, evaluate Pass 1 on committed Pass-0 state, then commit Pass 0.
    for (int t = 0; t < T; ++t) {
        gdn_conv_l2_multi(d_hist_ref, d_qkv_p1 + (size_t) t * C, d_cw, d_hp1_ref + (size_t) t * C, C, 2 * HK, EPS, 1,
                          nullptr, 0, false);
        gdn_step_norm_multi(d_st_ref, d_hp1_ref + (size_t) t * C, C, d_gp1 + (size_t) t * HV, d_bp1 + (size_t) t * HV,
                            d_zp1 + (size_t) t * ZV, d_gamma, EPS, d_y_ref + (size_t) t * ZV, HK, HV, 1, nullptr,
                            nullptr);
        gdn_conv_l2_multi(d_hist_ref, d_qkv_p0 + (size_t) t * C, d_cw, d_hp0_ref + (size_t) t * C, C, 2 * HK, EPS, 1,
                          nullptr, 0, true);
        gdn_step_norm_multi(d_st_ref, d_hp0_ref + (size_t) t * C, C, d_gp0 + (size_t) t * HV, d_bp0 + (size_t) t * HV,
                            d_zp0 + (size_t) t * ZV, d_gamma, EPS, d_y_tmp, HK, HV, 1, d_one, nullptr);
    }

    // Batched T=4 commit_p1 path:
    gdn_conv_l2_multi(d_hist_bat, d_qkv_p0, d_cw, d_hp0_bat, C, 2 * HK, EPS, T, nullptr, 0, false);
    gdn_conv_l2_multi(d_hist_bat, d_qkv_p1, d_cw, d_hp1_bat, C, 2 * HK, EPS, T, nullptr, 0, false, d_qkv_p0);
    gdn_step_norm_cp1_multi(d_st_bat, d_hp1_bat, d_hp0_bat, C, d_gp1, d_bp1, d_gp0, d_bp0, d_zp1, d_gamma, EPS,
                            d_y_bat, HK, HV, T, nullptr, 0, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> hp1_ref((size_t) T * C), hp1_bat((size_t) T * C);
    std::vector<float> y_ref((size_t) T * ZV), y_bat((size_t) T * ZV);
    std::vector<float> st_after(st_elems);
    cudaMemcpy(hp1_ref.data(), d_hp1_ref, hp1_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hp1_bat.data(), d_hp1_bat, hp1_bat.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(y_bat.data(), d_y_bat, y_bat.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(st_after.data(), d_st_bat, st_elems * sizeof(float), cudaMemcpyDeviceToHost);

    check_eq_int("gdn_cp1_conv_bit_exact", std::memcmp(hp1_ref.data(), hp1_bat.data(), hp1_ref.size() * 4), 0);
    check_eq_int("gdn_cp1_step_bit_exact", std::memcmp(y_ref.data(), y_bat.data(), y_ref.size() * 4), 0);
    check_eq_int("gdn_cp1_state_untouched", std::memcmp(h_st0.data(), st_after.data(), st_elems * 4), 0);

    for (float* p : {d_st_ref, d_st_bat, d_hist_ref, d_hist_bat, d_cw, d_gamma, d_qkv_p0, d_qkv_p1, d_gp0, d_gp1,
                     d_bp0, d_bp1, d_zp0, d_zp1, d_hp0_ref, d_hp1_ref, d_hp0_bat, d_hp1_bat, d_y_ref, d_y_bat, d_y_tmp})
        cudaFree(p);
    cudaFree(d_one);
}

}  // namespace

int main() {
    test_hc_syndrome_identities();
    test_think_and_sticky_close_gating();
    test_adaptive_stats_and_predicates();
    if (has_cuda_device()) {
        test_gpu_adapter_load_syndrome_and_masked_copy();
        test_gpu_gdn_commit_p1_exact_parity();
    } else {
        std::printf("loop_adapter_test: no CUDA device, skipping GPU checks\n");
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "loop_adapter_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("loop_adapter_test: ALL PASSED\n");
    return 0;
}
