// tests/core/dflash2_overflow_test.cu - the fp16-output-overflow regression for the native DFlash2 backend.
//
// The real checkpoint's residual reaches RMS ~4e4 and its sublayer outputs are larger still, so a
// backend that keeps ACTIVATIONS (or a projection's OUTPUT) in fp16 turns the draft rows into inf/NaN
// while the reference - fp16 matmul inputs, fp32 accumulation, fp32 outputs - stays finite.  That is
// a silent, consumer-visible failure: the proposal's q goes NaN and the draft is useless.
//
// This test builds a fixture whose numbers make that edge exact and checkable, with no model download:
//   hidden 32, 1 layer of "real" work and 4 identity layers, 1 q / 1 kv head x 32, vocab 32, rank 256,
//   top_k 16, one context tap over 2 hyper-connection streams, block 2 (1 slot), 2 context rows.
//   fc = I, every norm = ones, the convs are the identity (base tap0 = 1, tap1 = 0, projection = 0),
//   layer 0's v_proj = o_proj = 1000*I with q_proj = k_proj = 0 (uniform, non-causal attention), and
//   every other attention/MLP weight is 0.
// v and the whole step reduces to
//   attn = 1000 * [1..32]/rms  ->  o_proj  ->  1000*attn = 1e6 * [1..32]/rms   (above the FP16 limit)
//   res  = [1..32] + that                                                   (fp16 saturates)
//   out  = rmsnorm(res) = [1..32]/rms                                       (exact, finite)
// The test checks the direction and scale of the draft row. FP16 saturation produces inf/NaN.
// Clamping changes the channel ratios and fails the 1e-3 tolerance.
// Needs a CUDA device (exits 77 without one) and writes its fixture under the system temp directory.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kH = 32;        // draft hidden
constexpr int kTH = 32;       // target hidden per hyper-connection stream
constexpr int kHC = 2;        // hyper-connection streams
constexpr int kHeads = 1;     // q heads (head_dim 32)
constexpr int kKv = 1;
constexpr int kHd = 32;
constexpr int kInter = 32;
constexpr int kVocab = 32;
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr int kTaps = 1;
constexpr int kCtaps = 2;
constexpr int kGroup = 16;
constexpr int kGroups = kH / kGroup;
constexpr int kLayers = 5;
constexpr int kBlock = 2;     // -> one slot
constexpr int kCtx = 2;       // context rows appended

/// bf16 bits of `f` (the fixture uses only values that are exact in bf16).
uint16_t bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t) (u >> 16);
}

struct Tensor {
    std::string name;
    std::vector<int64_t> dims;
    std::vector<uint16_t> data;
};

void add(std::vector<Tensor>& ts, const char* name, std::vector<int64_t> dims, const std::vector<float>& v) {
    Tensor t;
    t.name = name;
    t.dims = std::move(dims);
    t.data.reserve(v.size());
    for (float f : v) t.data.push_back(bf16(f));
    ts.push_back(std::move(t));
}

void add_zeros(std::vector<Tensor>& ts, const std::string& name, std::vector<int64_t> dims) {
    int64_t n = 1;
    for (int64_t d : dims) n *= d;
    add(ts, name.c_str(), std::move(dims), std::vector<float>((size_t) n, 0.0f));
}

void add_ones(std::vector<Tensor>& ts, const std::string& name, int64_t n) {
    add(ts, name.c_str(), {n}, std::vector<float>((size_t) n, 1.0f));
}

/// Identity [n, n].
void add_identity(std::vector<Tensor>& ts, const std::string& name, int n, float scale) {
    std::vector<float> v((size_t) n * n, 0.0f);
    for (int i = 0; i < n; ++i) v[(size_t) i * n + i] = scale;
    add(ts, name.c_str(), {n, n}, v);
}

bool write_file(const std::filesystem::path& path, const std::string& bytes, std::string& err) {
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) {
        err = "cannot create " + path.string();
        return false;
    }
    const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    if (n != bytes.size()) {
        err = "short write to " + path.string();
        return false;
    }
    return true;
}

/// A minimal safetensors file (BF16, contiguous) plus the config.json the loader validates.
bool write_fixture(const std::filesystem::path& dir, std::string& err) {
    std::vector<Tensor> ts;
    add_identity(ts, "fc.weight", kH, 1.0f);
    add_ones(ts, "hidden_norm.weight", kH);
    add_ones(ts, "norm.weight", kH);
    add_zeros(ts, "candidate_selector.hidden_projection.weight", {kRank, kH});
    add_zeros(ts, "candidate_selector.predecessor_codebook", {kVocab, kRank});
    add_zeros(ts, "candidate_selector.successor_codebook", {kVocab, kRank});
    for (int li = 0; li < kLayers; ++li) {
        const std::string p = "layers." + std::to_string(li) + ".";
        add_ones(ts, p + "input_layernorm.weight", kH);
        add_ones(ts, p + "post_attention_layernorm.weight", kH);
        add_ones(ts, p + "self_attn.q_norm.weight", kHd);
        add_ones(ts, p + "self_attn.k_norm.weight", kHd);
        add_zeros(ts, p + "self_attn.q_proj.weight", {kHeads * kHd, kH});
        add_zeros(ts, p + "self_attn.k_proj.weight", {kKv * kHd, kH});
        // the one layer that does the work: a uniform attention whose value is 1000x the input
        add_identity(ts, p + "self_attn.v_proj.weight", kH, li == 0 ? 1000.0f : 0.0f);
        add_identity(ts, p + "self_attn.o_proj.weight", kH, li == 0 ? 1000.0f : 0.0f);
        add_zeros(ts, p + "mlp.gate_proj.weight", {kInter, kH});
        add_zeros(ts, p + "mlp.up_proj.weight", {kInter, kH});
        add_zeros(ts, p + "mlp.down_proj.weight", {kH, kInter});
        for (const char* conv : {"attention_conv", "mlp_conv"}) {
            const std::string c = p + conv + ".";
            std::vector<float> base((size_t) 2 * kCtaps * kH, 0.0f);   // [side, tap, channel]
            for (int side = 0; side < 2; ++side)
                for (int ch = 0; ch < kH; ++ch) base[(size_t) side * kCtaps * kH + ch] = 1.0f;   // tap 0
            add(ts, (c + "base_kernel").c_str(), {2, kCtaps, kH}, base);
            add_zeros(ts, c + "kernel_projection.weight", {2 * kCtaps * kGroups, kH});
        }
    }

    std::string hdr = "{";
    std::string blob;
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const Tensor& t = ts[i];
        const uint64_t bytes = (uint64_t) t.data.size() * 2;
        if (i != 0) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.dims.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.dims[d]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
        blob.append(reinterpret_cast<const char*>(t.data.data()), (size_t) bytes);
    }
    hdr += "}";

    std::string file;
    const uint64_t n = hdr.size();
    file.append(reinterpret_cast<const char*>(&n), 8);
    file += hdr;
    file += blob;
    if (!write_file(dir / "model.safetensors", file, err)) return false;

    const std::string cfg =
        "{\"architectures\":[\"DFlash2DraftModel\"],\"attention_bias\":false,"
        "\"dflash_config\":{\"block_size\":" + std::to_string(kBlock) +
        ",\"conv_group_size\":" + std::to_string(kGroup) + ",\"conv_kernel_size\":" + std::to_string(kCtaps) +
        ",\"mask_token_id\":1,\"selector_rank\":" + std::to_string(kRank) +
        ",\"selector_top_k\":" + std::to_string(kTopK) + ",\"target_layer_ids\":[1]},"
        "\"dtype\":\"bfloat16\",\"head_dim\":" + std::to_string(kHd) + ",\"hidden_act\":\"silu\","
        "\"hidden_size\":" + std::to_string(kH) + ",\"intermediate_size\":" + std::to_string(kInter) +
        ",\"is_causal\":false,\"layer_types\":[\"sliding_attention\",\"sliding_attention\","
        "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"],\"model_type\":\"qwen3\","
        "\"num_attention_heads\":" + std::to_string(kHeads) + ",\"num_hidden_layers\":" +
        std::to_string(kLayers) + ",\"num_key_value_heads\":" + std::to_string(kKv) + ","
        "\"num_target_layers\":48,\"rms_norm_eps\":1e-06,"
        "\"rope_parameters\":{\"rope_theta\":10000,\"rope_type\":\"default\"},"
        "\"sliding_window\":2048,\"use_sliding_window\":true,\"vocab_size\":" + std::to_string(kVocab) + "}";
    if (!write_file(dir / "config.json", cfg, err)) return false;
    return true;
}

bool head_fn(void* ctx, const float* rows, int n_rows, float* logits, void* stream, std::string& err);

/// Non-zero multi-block fixture exercising:
///  - n_in = 320 > 256 (multi-block blk += 8 loop in gemm_q8_dp4a_kernel)
///  - n_tok = 6 > kTileM = 4 (blockIdx.y > 0 tiling)
///  - non-zero SwiGLU MLP (swiglu_q8_kernel + down_proj)
///  - non-zero conv kernel_projection, hidden_projection, pred/succ codebooks (gather_rows_q8_kernel)
bool test_q8_multiblock_parity() {
    constexpr int qH = 320;
    constexpr int qTH = 320;
    constexpr int qHC = 1;
    constexpr int qHeads = 5;
    constexpr int qKv = 1;
    constexpr int qHd = 64;
    constexpr int qInter = 320;
    constexpr int qVocab = 32;
    constexpr int qRank = 256;
    constexpr int qTopK = 16;
    constexpr int qTaps = 1;
    constexpr int qCtaps = 2;
    constexpr int qGroup = 16;
    constexpr int qGroups = qH / qGroup;
    constexpr int qLayers = 2;
    constexpr int qBlock = 6;
    constexpr int qCtx = 6;

    struct TempDir {
        std::filesystem::path path;
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } tmp;
    tmp.path = std::filesystem::temp_directory_path() /
               ("strata_dflash2_q8_parity_" +
                std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    std::filesystem::create_directories(tmp.path, ec);

    uint64_t st_rng = 0x9e3779b97f4a7c15ULL;
    auto next_f = [&](float scale) -> float {
        st_rng ^= st_rng >> 12;
        st_rng ^= st_rng << 25;
        st_rng ^= st_rng >> 27;
        const uint32_t v = (uint32_t) ((st_rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) v / (float) (1u << 24) * 2.0f - 1.0f) * scale;
    };
    auto add_rand = [&](std::vector<Tensor>& ts, const std::string& name, std::vector<int64_t> dims, float scale) {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        std::vector<float> v((size_t) n);
        for (int64_t i = 0; i < n; ++i) v[(size_t) i] = next_f(scale);
        add(ts, name.c_str(), std::move(dims), v);
    };

    std::vector<Tensor> ts;
    add_rand(ts, "fc.weight", {qH, qTaps * qTH}, 0.08f);
    add_ones(ts, "hidden_norm.weight", qH);
    add_ones(ts, "norm.weight", qH);
    add_rand(ts, "candidate_selector.hidden_projection.weight", {qRank, qH}, 0.15f);
    add_rand(ts, "candidate_selector.predecessor_codebook", {qVocab, qRank}, 0.25f);
    add_rand(ts, "candidate_selector.successor_codebook", {qVocab, qRank}, 0.25f);
    for (int li = 0; li < qLayers; ++li) {
        const std::string p = "layers." + std::to_string(li) + ".";
        add_ones(ts, p + "input_layernorm.weight", qH);
        add_ones(ts, p + "post_attention_layernorm.weight", qH);
        add_ones(ts, p + "self_attn.q_norm.weight", qHd);
        add_ones(ts, p + "self_attn.k_norm.weight", qHd);
        add_rand(ts, p + "self_attn.q_proj.weight", {qHeads * qHd, qH}, 0.08f);
        add_rand(ts, p + "self_attn.k_proj.weight", {qKv * qHd, qH}, 0.08f);
        add_rand(ts, p + "self_attn.v_proj.weight", {qKv * qHd, qH}, 0.08f);
        add_rand(ts, p + "self_attn.o_proj.weight", {qH, qHeads * qHd}, 0.08f);
        add_rand(ts, p + "mlp.gate_proj.weight", {qInter, qH}, 0.08f);
        add_rand(ts, p + "mlp.up_proj.weight", {qInter, qH}, 0.08f);
        add_rand(ts, p + "mlp.down_proj.weight", {qH, qInter}, 0.08f);
        for (const char* conv : {"attention_conv", "mlp_conv"}) {
            const std::string c = p + conv + ".";
            std::vector<float> base((size_t) 2 * qCtaps * qH, 0.0f);
            for (int side = 0; side < 2; ++side)
                for (int ch = 0; ch < qH; ++ch) base[(size_t) side * qCtaps * qH + ch] = 1.0f;
            add(ts, (c + "base_kernel").c_str(), {2, qCtaps, qH}, base);
            add_rand(ts, c + "kernel_projection.weight", {2 * qCtaps * qGroups, qH}, 0.05f);
        }
    }

    std::string hdr = "{";
    std::string blob;
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const Tensor& t = ts[i];
        const uint64_t bytes = (uint64_t) t.data.size() * 2;
        if (i != 0) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.dims.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.dims[d]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
        blob.append(reinterpret_cast<const char*>(t.data.data()), (size_t) bytes);
    }
    hdr += "}";
    std::string file;
    const uint64_t n = hdr.size();
    file.append(reinterpret_cast<const char*>(&n), 8);
    file += hdr;
    file += blob;
    std::string err;
    if (!write_file(tmp.path / "model.safetensors", file, err)) {
        std::fprintf(stderr, "q8 parity safetensors: %s\n", err.c_str());
        return false;
    }
    const std::string cfg_json =
        "{\"architectures\":[\"DFlash2DraftModel\"],\"attention_bias\":false,"
        "\"dflash_config\":{\"block_size\":" + std::to_string(qBlock) +
        ",\"conv_group_size\":" + std::to_string(qGroup) + ",\"conv_kernel_size\":" + std::to_string(qCtaps) +
        ",\"mask_token_id\":1,\"selector_rank\":" + std::to_string(qRank) +
        ",\"selector_top_k\":" + std::to_string(qTopK) + ",\"target_layer_ids\":[1]},"
        "\"dtype\":\"bfloat16\",\"head_dim\":" + std::to_string(qHd) + ",\"hidden_act\":\"silu\","
        "\"hidden_size\":" + std::to_string(qH) + ",\"intermediate_size\":" + std::to_string(qInter) +
        ",\"is_causal\":false,\"layer_types\":[\"sliding_attention\",\"sliding_attention\"],"
        "\"model_type\":\"qwen3\","
        "\"num_attention_heads\":" + std::to_string(qHeads) + ",\"num_hidden_layers\":" +
        std::to_string(qLayers) + ",\"num_key_value_heads\":" + std::to_string(qKv) + ","
        "\"num_target_layers\":48,\"rms_norm_eps\":1e-06,"
        "\"rope_parameters\":{\"rope_theta\":10000,\"rope_type\":\"default\"},"
        "\"sliding_window\":2048,\"use_sliding_window\":true,\"vocab_size\":" + std::to_string(qVocab) + "}";
    if (!write_file(tmp.path / "config.json", cfg_json, err)) {
        std::fprintf(stderr, "q8 parity config: %s\n", err.c_str());
        return false;
    }

    std::vector<float> emb((size_t) qBlock * qH);
    for (size_t i = 0; i < emb.size(); ++i) emb[i] = next_f(0.8f);
    std::vector<float> feats((size_t) qTaps * qCtx * qHC * qTH);
    for (size_t i = 0; i < feats.size(); ++i) feats[i] = next_f(0.8f);

    float* d_emb = nullptr;
    float* d_feats = nullptr;
    if (cudaMalloc(&d_emb, emb.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_feats, feats.size() * sizeof(float)) != cudaSuccess) {
        if (d_emb) cudaFree(d_emb);
        if (d_feats) cudaFree(d_feats);
        return false;
    }
    cudaMemcpy(d_emb, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_feats, feats.data(), feats.size() * sizeof(float), cudaMemcpyHostToDevice);

    strata::core::DFlash2Config cfg;
    cfg.model_dir = tmp.path.string();
    cfg.device = 0;
    cfg.block_size = qBlock;
    cfg.n_taps = qTaps;
    cfg.tap_layers = {1};
    cfg.target_hidden = qTH;
    cfg.hc_streams = qHC;
    cfg.draft_hidden = qH;
    cfg.vocab = qVocab;
    cfg.max_context = 2047;
    cfg.sliding_window = 2048;
    cfg.top_k = qTopK;

    auto run_arm = [&](bool q8, std::vector<float>& ph_out, std::vector<float>& q_out) -> bool {
        strata::core::DFlash2Config c = cfg;
        c.q8_proj = q8;
        c.q8_codebook = q8;
        strata::core::DFlash2Backend b;
        if (!b.load(c, err)) { std::fprintf(stderr, "q8 parity load(%d): %s\n", (int) q8, err.c_str()); return false; }
        b.set_target_head(head_fn, nullptr);
        if (!b.append_features(d_feats, qCtx, 0, 0, err)) {
            std::fprintf(stderr, "q8 parity append(%d): %s\n", (int) q8, err.c_str());
            return false;
        }
        const float u[qBlock - 1] = {0.25f, 0.55f, 0.15f, 0.75f, 0.40f};
        strata::core::DFlash2Proposal p_out;
        if (!b.propose(3, qCtx, d_emb, 1.0f, /*greedy=*/false, u, p_out, err)) {
            std::fprintf(stderr, "q8 parity propose(%d): %s\n", (int) q8, err.c_str());
            return false;
        }
        const size_t qn = (size_t) p_out.n_slots * (size_t) p_out.n_cand;
        q_out.assign(p_out.q, p_out.q + qn);
        ph_out.resize((size_t) b.slots() * qH);
        if (!b.copy_pred_hidden(ph_out.data(), err)) {
            std::fprintf(stderr, "q8 parity copy_pred_hidden(%d): %s\n", (int) q8, err.c_str());
            return false;
        }
        return true;
    };

    std::vector<float> ph16, ph8, q16, q8;
    bool ok = run_arm(false, ph16, q16) && run_arm(true, ph8, q8);
    cudaFree(d_emb);
    cudaFree(d_feats);
    if (!ok) return false;

    double dot = 0.0, n16 = 0.0, n8 = 0.0;
    for (size_t i = 0; i < ph16.size(); ++i) {
        if (!std::isfinite(ph8[i])) {
            std::fprintf(stderr, "q8 parity: non-finite pred_hidden[%zu]\n", i);
            return false;
        }
        dot += (double) ph16[i] * (double) ph8[i];
        n16 += (double) ph16[i] * (double) ph16[i];
        n8 += (double) ph8[i] * (double) ph8[i];
    }
    const double cos_sim = dot / (std::sqrt(n16 * n8) + 1e-12);
    double max_q_diff = 0.0;
    for (size_t i = 0; i < q16.size(); ++i) {
        if (!std::isfinite(q8[i])) {
            std::fprintf(stderr, "q8 parity: non-finite q[%zu]\n", i);
            return false;
        }
        max_q_diff = std::max(max_q_diff, std::fabs((double) q16[i] - (double) q8[i]));
    }
    std::printf("dflash2 q8_32 multi-block parity (H=%d, B=%d, L=%d): pred_hidden cos=%.6f, max_q_diff=%.5f\n",
                qH, qBlock, qLayers, cos_sim, max_q_diff);
    if (cos_sim < 0.995 || max_q_diff > 0.05) {
        std::fprintf(stderr, "q8 parity failed: cos=%.6f (<0.995) or max_q_diff=%.5f (>0.05)\n",
                     cos_sim, max_q_diff);
        return false;
    }
    return true;
}

/// Edge-case regressions for Q8_32 + public backend API:
///  1. Asymmetric geometry (hidden=320, target_hidden=8, taps=1, inter=32, B=6) with m=256 context rows
///     verifying scratch buffer sizing (x_q8/x_q8_s >= 256*320) + truncate() ring rollback.
///  2. Large codebook value (65536.0f) rejected cleanly by Q8 codebook loader (no fp16 Inf/NaN).
///  3. Tiny nonzero block (amax=1e-6f) preserved by FP32 weight scales (no fp16 scale underflow to 0).
bool test_q8_edge_cases() {
    auto write_st = [](const std::filesystem::path& dir, const std::vector<Tensor>& ts,
                       const std::string& cfg_json, std::string& err) -> bool {
        std::string hdr = "{", blob;
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const Tensor& t = ts[i];
            const uint64_t bytes = (uint64_t) t.data.size() * 2;
            if (i != 0) hdr += ",";
            hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.dims.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.dims[d]);
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
            blob.append(reinterpret_cast<const char*>(t.data.data()), (size_t) bytes);
        }
        hdr += "}";
        std::string file;
        const uint64_t n = hdr.size();
        file.append(reinterpret_cast<const char*>(&n), 8);
        file += hdr;
        file += blob;
        return write_file(dir / "model.safetensors", file, err) && write_file(dir / "config.json", cfg_json, err);
    };

    struct TempDir {
        std::filesystem::path path;
        ~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    };
    const auto stamp = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    std::string err;

    // --- 1. Asymmetric scratch sizing (hidden=320, target_hidden=8, inter=32, B=6, m=256) + truncate()
    {
        constexpr int aH = 320, aTH = 8, aInter = 32, aBlock = 6, aCtx = 256;
        TempDir tmp{std::filesystem::temp_directory_path() / ("strata_df2_asym_" + std::to_string(stamp))};
        std::error_code ec;
        std::filesystem::create_directories(tmp.path, ec);

        std::vector<Tensor> ts;
        add_zeros(ts, "fc.weight", {aH, aTH});
        add_ones(ts, "hidden_norm.weight", aH);
        add_ones(ts, "norm.weight", aH);
        add_zeros(ts, "candidate_selector.hidden_projection.weight", {kRank, aH});
        add_zeros(ts, "candidate_selector.predecessor_codebook", {kVocab, kRank});
        add_zeros(ts, "candidate_selector.successor_codebook", {kVocab, kRank});
        const std::string p = "layers.0.";
        add_ones(ts, p + "input_layernorm.weight", aH);
        add_ones(ts, p + "post_attention_layernorm.weight", aH);
        add_ones(ts, p + "self_attn.q_norm.weight", 64);
        add_ones(ts, p + "self_attn.k_norm.weight", 64);
        add_zeros(ts, p + "self_attn.q_proj.weight", {aH, aH});
        add_zeros(ts, p + "self_attn.k_proj.weight", {64, aH});
        add_zeros(ts, p + "self_attn.v_proj.weight", {64, aH});
        add_zeros(ts, p + "self_attn.o_proj.weight", {aH, aH});
        add_zeros(ts, p + "mlp.gate_proj.weight", {aInter, aH});
        add_zeros(ts, p + "mlp.up_proj.weight", {aInter, aH});
        add_zeros(ts, p + "mlp.down_proj.weight", {aH, aInter});
        for (const char* conv : {"attention_conv", "mlp_conv"}) {
            std::vector<float> base((size_t) 2 * kCtaps * aH, 0.0f);
            for (int side = 0; side < 2; ++side)
                for (int ch = 0; ch < aH; ++ch) base[(size_t) side * kCtaps * aH + ch] = 1.0f;
            add(ts, (p + conv + ".base_kernel").c_str(), {2, kCtaps, aH}, base);
            add_zeros(ts, p + conv + ".kernel_projection.weight", {2 * kCtaps * (aH / kGroup), aH});
        }
        const std::string cfg_json =
            "{\"architectures\":[\"DFlash2DraftModel\"],\"attention_bias\":false,"
            "\"dflash_config\":{\"block_size\":6,\"conv_group_size\":16,\"conv_kernel_size\":2,"
            "\"mask_token_id\":1,\"selector_rank\":256,\"selector_top_k\":16,\"target_layer_ids\":[1]},"
            "\"dtype\":\"bfloat16\",\"head_dim\":64,\"hidden_act\":\"silu\",\"hidden_size\":320,"
            "\"intermediate_size\":32,\"is_causal\":false,\"layer_types\":[\"sliding_attention\"],"
            "\"model_type\":\"qwen3\",\"num_attention_heads\":5,\"num_hidden_layers\":1,"
            "\"num_key_value_heads\":1,\"num_target_layers\":48,\"rms_norm_eps\":1e-06,"
            "\"rope_parameters\":{\"rope_theta\":10000,\"rope_type\":\"default\"},"
            "\"sliding_window\":2048,\"use_sliding_window\":true,\"vocab_size\":32}";
        if (!write_st(tmp.path, ts, cfg_json, err)) { std::fprintf(stderr, "asym fixture: %s\n", err.c_str()); return false; }

        strata::core::DFlash2Config cfg;
        cfg.model_dir = tmp.path.string();
        cfg.device = 0;
        cfg.block_size = aBlock;
        cfg.n_taps = 1;
        cfg.tap_layers = {1};
        cfg.target_hidden = aTH;
        cfg.hc_streams = 1;
        cfg.draft_hidden = aH;
        cfg.vocab = kVocab;
        cfg.max_context = 2047;
        cfg.sliding_window = 2048;
        cfg.top_k = kTopK;
        cfg.q8_proj = true;
        cfg.q8_codebook = true;

        strata::core::DFlash2Backend b;
        if (!b.load(cfg, err)) { std::fprintf(stderr, "asym load: %s\n", err.c_str()); return false; }
        b.set_target_head(head_fn, nullptr);
        float *d_emb = nullptr, *d_feats = nullptr;
        if (cudaMalloc(&d_emb, (size_t) aBlock * aH * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_feats, (size_t) aCtx * aTH * sizeof(float)) != cudaSuccess) {
            if (d_emb) cudaFree(d_emb);
            if (d_feats) cudaFree(d_feats);
            return false;
        }
        cudaMemset(d_emb, 0, (size_t) aBlock * aH * sizeof(float));
        cudaMemset(d_feats, 0, (size_t) aCtx * aTH * sizeof(float));
        bool ok = b.append_features(d_feats, aCtx, 0, 0, err);
        if (ok) {
            b.truncate(250);
            if (b.next_pos() != 250 || b.ctx_len() != 250) {
                std::fprintf(stderr, "truncate failed: next_pos=%lld ctx_len=%lld\n",
                             (long long) b.next_pos(), (long long) b.ctx_len());
                ok = false;
            }
        }
        strata::core::DFlash2Proposal pr;
        if (ok) ok = b.append_features(d_feats, 4, 0, 250, err);
        if (ok) ok = b.propose(0, 254, d_emb, 1.0f, true, nullptr, pr, err);
        cudaFree(d_emb);
        cudaFree(d_feats);
        if (!ok) { std::fprintf(stderr, "asym/truncate test failed: %s\n", err.c_str()); return false; }
    }

    // --- 2. Large codebook value (65536.0f) must be rejected cleanly by Q8 codebook loader
    {
        TempDir tmp{std::filesystem::temp_directory_path() / ("strata_df2_bigcb_" + std::to_string(stamp))};
        std::error_code ec;
        std::filesystem::create_directories(tmp.path, ec);
        if (!write_fixture(tmp.path, err)) return false;
        // Overwrite fixture with predecessor_codebook containing 65536.0f
        std::vector<Tensor> ts;
        add_identity(ts, "fc.weight", kH, 1.0f);
        add_ones(ts, "hidden_norm.weight", kH);
        add_ones(ts, "norm.weight", kH);
        add_zeros(ts, "candidate_selector.hidden_projection.weight", {kRank, kH});
        std::vector<float> big_cb((size_t) kVocab * kRank, 0.0f);
        big_cb[0] = 65536.0f;
        add(ts, "candidate_selector.predecessor_codebook", {kVocab, kRank}, big_cb);
        add_zeros(ts, "candidate_selector.successor_codebook", {kVocab, kRank});
        for (int li = 0; li < kLayers; ++li) {
            const std::string p = "layers." + std::to_string(li) + ".";
            add_ones(ts, p + "input_layernorm.weight", kH);
            add_ones(ts, p + "post_attention_layernorm.weight", kH);
            add_ones(ts, p + "self_attn.q_norm.weight", kHd);
            add_ones(ts, p + "self_attn.k_norm.weight", kHd);
            add_zeros(ts, p + "self_attn.q_proj.weight", {kHeads * kHd, kH});
            add_zeros(ts, p + "self_attn.k_proj.weight", {kKv * kHd, kH});
            add_zeros(ts, p + "self_attn.v_proj.weight", {kKv * kHd, kH});
            add_zeros(ts, p + "self_attn.o_proj.weight", {kH, kHeads * kHd});
            add_zeros(ts, p + "mlp.gate_proj.weight", {kInter, kH});
            add_zeros(ts, p + "mlp.up_proj.weight", {kInter, kH});
            add_zeros(ts, p + "mlp.down_proj.weight", {kH, kInter});
            for (const char* conv : {"attention_conv", "mlp_conv"}) {
                std::vector<float> base((size_t) 2 * kCtaps * kH, 0.0f);
                for (int side = 0; side < 2; ++side)
                    for (int ch = 0; ch < kH; ++ch) base[(size_t) side * kCtaps * kH + ch] = 1.0f;
                add(ts, (p + conv + ".base_kernel").c_str(), {2, kCtaps, kH}, base);
                add_zeros(ts, p + conv + ".kernel_projection.weight", {2 * kCtaps * kGroups, kH});
            }
        }
        // Keep config.json written by write_fixture, overwrite model.safetensors
        std::string hdr = "{", blob;
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const Tensor& t = ts[i];
            const uint64_t bytes = (uint64_t) t.data.size() * 2;
            if (i != 0) hdr += ",";
            hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.dims.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.dims[d]);
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
            blob.append(reinterpret_cast<const char*>(t.data.data()), (size_t) bytes);
        }
        hdr += "}";
        std::string file;
        const uint64_t n = hdr.size();
        file.append(reinterpret_cast<const char*>(&n), 8);
        file += hdr;
        file += blob;
        if (!write_file(tmp.path / "model.safetensors", file, err)) return false;

        strata::core::DFlash2Config cfg;
        cfg.model_dir = tmp.path.string();
        cfg.device = 0;
        cfg.block_size = kBlock;
        cfg.n_taps = kTaps;
        cfg.tap_layers = {1};
        cfg.target_hidden = kTH;
        cfg.hc_streams = kHC;
        cfg.draft_hidden = kH;
        cfg.vocab = kVocab;
        cfg.max_context = 2047;
        cfg.sliding_window = 2048;
        cfg.top_k = kTopK;
        cfg.q8_codebook = true;

        strata::core::DFlash2Backend b;
        std::string load_err;
        if (b.load(cfg, load_err)) {
            std::fprintf(stderr, "big codebook (65536.0f) should have been rejected by Q8 loader\n");
            return false;
        }
    }

    // --- 3. Tiny nonzero block (amax = 1e-6f): FP32 weight scales must NOT underflow to zero
    {
        TempDir tmp{std::filesystem::temp_directory_path() / ("strata_df2_tiny_" + std::to_string(stamp))};
        std::error_code ec;
        std::filesystem::create_directories(tmp.path, ec);
        if (!write_fixture(tmp.path, err)) return false;
        std::vector<Tensor> ts;
        add_identity(ts, "fc.weight", kH, 1.0f);
        add_ones(ts, "hidden_norm.weight", kH);
        add_ones(ts, "norm.weight", kH);
        add_zeros(ts, "candidate_selector.hidden_projection.weight", {kRank, kH});
        add_zeros(ts, "candidate_selector.predecessor_codebook", {kVocab, kRank});
        add_zeros(ts, "candidate_selector.successor_codebook", {kVocab, kRank});
        for (int li = 0; li < kLayers; ++li) {
            const std::string p = "layers." + std::to_string(li) + ".";
            add_ones(ts, p + "input_layernorm.weight", kH);
            add_ones(ts, p + "post_attention_layernorm.weight", kH);
            add_ones(ts, p + "self_attn.q_norm.weight", kHd);
            add_ones(ts, p + "self_attn.k_norm.weight", kHd);
            add_zeros(ts, p + "self_attn.q_proj.weight", {kHeads * kHd, kH});
            add_zeros(ts, p + "self_attn.k_proj.weight", {kKv * kHd, kH});
            // Layer 0: v_proj = 1e-6 * I, o_proj = 1e6 * I -> product = I (would be 0 if 1e-6 scale underflowed!)
            add_identity(ts, p + "self_attn.v_proj.weight", kH, li == 0 ? 1e-6f : 0.0f);
            add_identity(ts, p + "self_attn.o_proj.weight", kH, li == 0 ? 1e6f : 0.0f);
            add_zeros(ts, p + "mlp.gate_proj.weight", {kInter, kH});
            add_zeros(ts, p + "mlp.up_proj.weight", {kInter, kH});
            add_zeros(ts, p + "mlp.down_proj.weight", {kH, kInter});
            for (const char* conv : {"attention_conv", "mlp_conv"}) {
                std::vector<float> base((size_t) 2 * kCtaps * kH, 0.0f);
                for (int side = 0; side < 2; ++side)
                    for (int ch = 0; ch < kH; ++ch) base[(size_t) side * kCtaps * kH + ch] = 1.0f;
                add(ts, (p + conv + ".base_kernel").c_str(), {2, kCtaps, kH}, base);
                add_zeros(ts, p + conv + ".kernel_projection.weight", {2 * kCtaps * kGroups, kH});
            }
        }
        std::string hdr = "{", blob;
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const Tensor& t = ts[i];
            const uint64_t bytes = (uint64_t) t.data.size() * 2;
            if (i != 0) hdr += ",";
            hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.dims.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.dims[d]);
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
            blob.append(reinterpret_cast<const char*>(t.data.data()), (size_t) bytes);
        }
        hdr += "}";
        std::string file;
        const uint64_t n = hdr.size();
        file.append(reinterpret_cast<const char*>(&n), 8);
        file += hdr;
        file += blob;
        if (!write_file(tmp.path / "model.safetensors", file, err)) return false;

        strata::core::DFlash2Config cfg;
        cfg.model_dir = tmp.path.string();
        cfg.device = 0;
        cfg.block_size = kBlock;
        cfg.n_taps = kTaps;
        cfg.tap_layers = {1};
        cfg.target_hidden = kTH;
        cfg.hc_streams = kHC;
        cfg.draft_hidden = kH;
        cfg.vocab = kVocab;
        cfg.max_context = 2047;
        cfg.sliding_window = 2048;
        cfg.top_k = kTopK;
        cfg.q8_proj = true;

        strata::core::DFlash2Backend b;
        if (!b.load(cfg, err)) { std::fprintf(stderr, "tiny load: %s\n", err.c_str()); return false; }
        b.set_target_head(head_fn, nullptr);
        // Distinct emb vs feats: emb = [1, 1, ..., 1], feats = [1..32].
        // With v_proj=1e-6*I and o_proj=1e6*I, residual = emb + attn_out (nonzero shift along [1..32]/rms).
        // If 1e-6 underflowed to 0, pred_hidden would be flat [1, 1, ..., 1] (zero variance!).
        std::vector<float> emb((size_t) kBlock * kH, 1.0f);
        std::vector<float> feats((size_t) kTaps * kCtx * kHC * kTH);
        for (size_t i = 0; i < feats.size(); ++i) feats[i] = (float) ((int) (i % kTH) + 1);
        float *d_emb = nullptr, *d_feats = nullptr;
        if (cudaMalloc(&d_emb, emb.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_feats, feats.size() * sizeof(float)) != cudaSuccess) {
            if (d_emb) cudaFree(d_emb);
            if (d_feats) cudaFree(d_feats);
            return false;
        }
        cudaMemcpy(d_emb, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_feats, feats.data(), feats.size() * sizeof(float), cudaMemcpyHostToDevice);
        strata::core::DFlash2Proposal pr;
        bool ok = b.append_features(d_feats, kCtx, 0, 0, err) &&
                  b.propose(0, kCtx, d_emb, 1.0f, true, nullptr, pr, err);
        std::vector<float> ph((size_t) b.slots() * kH);
        if (ok) ok = b.copy_pred_hidden(ph.data(), err);
        cudaFree(d_emb);
        cudaFree(d_feats);
        if (!ok) { std::fprintf(stderr, "tiny run failed: %s\n", err.c_str()); return false; }
        const float spread = std::fabs(ph[kH - 1] - ph[0]);
        if (!std::isfinite(spread) || spread < 0.1f) {
            std::fprintf(stderr, "tiny nonzero block (1e-6) underflowed! spread=%.6g\n", spread);
            return false;
        }
    }

    std::puts("dflash2 q8_32 edge cases (asym scratch + truncate + big codebook + tiny 1e-6 block): ok");
    return true;
}

/// The fixture's target head: logits[r][v] = (v * 13 + r) % 32 - 32 distinct values per row, so the
/// top-16 is unambiguous and recomputable here (nothing about the proposal is echoed from the backend).
float head_logit(int r, int v) { return (float) ((v * 13 + r) % kVocab); }

bool head_fn(void* ctx, const float* rows, int n_rows, float* logits, void* stream, std::string& err) {
    (void) ctx;
    (void) rows;
    std::vector<float> lg((size_t) n_rows * kVocab);
    for (int r = 0; r < n_rows; ++r)
        for (int v = 0; v < kVocab; ++v) lg[(size_t) r * kVocab + v] = head_logit(r, v);
    cudaError_t e = cudaMemcpyAsync(logits, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice,
                                    (cudaStream_t) stream);
    if (e != cudaSuccess) {
        err = cudaGetErrorString(e);
        return false;
    }
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}
void expected_topk(std::vector<int>& ids, std::vector<float>& vals) {
    std::vector<int> order(kVocab);
    for (int v = 0; v < kVocab; ++v) order[(size_t) v] = v;
    for (int i = 0; i < kVocab; ++i)
        for (int j = i + 1; j < kVocab; ++j) {
            const float a = head_logit(0, order[(size_t) i]), b = head_logit(0, order[(size_t) j]);
            if (b > a || (b == a && order[(size_t) j] < order[(size_t) i]))
                std::swap(order[(size_t) i], order[(size_t) j]);
        }
    ids.assign(order.begin(), order.begin() + kTopK);
    vals.clear();
    for (int id : ids) vals.push_back(head_logit(0, id));
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }

    // The fixture lives only for this run (RAII: removed on every exit path).
    struct TempDir {
        std::filesystem::path path;
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } tmp;
    tmp.path = std::filesystem::temp_directory_path() /
               ("strata_dflash2_overflow_" +
                std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    std::filesystem::create_directories(tmp.path, ec);
    std::string err;
    if (!write_fixture(tmp.path, err)) {
        std::fprintf(stderr, "fixture: %s\n", err.c_str());
        return 1;
    }

    strata::core::DFlash2Config cfg;
    cfg.model_dir = tmp.path.string();
    cfg.device = 0;
    cfg.block_size = kBlock;
    cfg.n_taps = kTaps;
    cfg.tap_layers = {1};
    cfg.target_hidden = kTH;
    cfg.hc_streams = kHC;
    cfg.draft_hidden = kH;
    cfg.vocab = kVocab;
    cfg.max_context = 2047;
    cfg.sliding_window = 2048;
    cfg.top_k = kTopK;

    strata::core::DFlash2Backend b;
    if (!b.load(cfg, err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    b.set_target_head(head_fn, nullptr);

    // block embeddings [B, H] and context features [taps][rows][hc * target_hidden]: [1..32] everywhere
    const int ctx_rows = kCtx;
    std::vector<float> emb((size_t) kBlock * kH);
    for (int r = 0; r < kBlock; ++r)
        for (int i = 0; i < kH; ++i) emb[(size_t) r * kH + i] = (float) (i + 1);
    std::vector<float> feats((size_t) kTaps * ctx_rows * kHC * kTH);
    for (size_t i = 0; i < feats.size(); ++i) feats[i] = (float) ((int) (i % kTH) + 1);

    float* d_emb = nullptr;
    float* d_feats = nullptr;
    if (cudaMalloc(&d_emb, emb.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_feats, feats.size() * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(d_emb, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_feats, feats.data(), feats.size() * sizeof(float), cudaMemcpyHostToDevice);

    int rc = 0;
    if (!b.append_features(d_feats, ctx_rows, 0, 0, err)) {
        std::fprintf(stderr, "append_features: %s\n", err.c_str());
        rc = 1;
    }

    strata::core::DFlash2Proposal p;
    if (rc == 0 && !b.propose(0, ctx_rows, d_emb, 1.0f, /*greedy=*/true, nullptr, p, err)) {
        std::fprintf(stderr, "propose: %s\n", err.c_str());
        rc = 1;
    }

    // ---- the draft row: exactly [1..32]/rms, finite.  fp16 saturation gives inf/NaN here, and a
    // clamped (or otherwise scaled) result misses the ratio by far more than the tolerance.
    if (rc == 0) {
        double sq = 0.0;
        for (int i = 1; i <= kH; ++i) sq += (double) i * i;
        const double rms = std::sqrt(sq / kH);
        std::vector<float> ph((size_t) b.slots() * kH);
        if (b.slots() != 1 || !b.copy_pred_hidden(ph.data(), err)) {
            std::fprintf(stderr, "copy_pred_hidden: %s\n", err.c_str());
            rc = 1;
        } else {
            double worst = 0.0;
            int worst_i = -1;
            bool finite = true;
            for (int i = 0; i < kH; ++i) {
                const double want = (double) (i + 1) / rms;
                const double got = ph[(size_t) i];
                if (!std::isfinite(got)) {   // fp16 saturation: inf/NaN, never a small difference
                    finite = false;
                    worst_i = i;
                    break;
                }
                const double d = std::fabs(got - want);
                if (d > worst) {
                    worst = d;
                    worst_i = i;
                }
            }
            if (!finite || worst > 1e-3) {
                std::fprintf(stderr,
                             "draft row is not [1..%d]/rms: %s at %d (got %.6g, want %.6g)\n", kH,
                             finite ? "worst |diff|" : "non-finite", worst_i,
                             worst_i >= 0 ? (double) ph[(size_t) worst_i] : 0.0,
                             worst_i >= 0 ? (double) (worst_i + 1) / rms : 0.0);
                rc = 1;
            }
        }
    }

    // ---- the proposal is the head's own top-16 (recomputed here), with q the selector's conditional
    // distribution: hidden_projection is 0 in this fixture, so score == unary and q == softmax(unary).
    if (rc == 0) {
        std::vector<int> want_ids;
        std::vector<float> want_vals;
        expected_topk(want_ids, want_vals);
        if (p.n_slots != 1 || p.n_cand != kTopK) {
            std::fprintf(stderr, "proposal shape %d slots x %d cand\n", p.n_slots, p.n_cand);
            rc = 1;
        }
        for (int c = 0; c < p.n_cand && rc == 0; ++c) {
            if (p.cand[c] != want_ids[(size_t) c] || !std::isfinite(p.unary[c]) ||
                std::fabs(p.unary[c] - want_vals[(size_t) c]) > 1e-5f) {
                std::fprintf(stderr, "candidate %d: got id %d val %g, want id %d val %g\n", c, p.cand[c],
                             (double) p.unary[c], want_ids[(size_t) c], (double) want_vals[(size_t) c]);
                rc = 1;
            }
        }
        // greedy: a point mass on the argmax of the row
        int best = 0;
        for (int c = 1; c < p.n_cand; ++c)
            if (p.unary[c] > p.unary[best]) best = c;
        if (rc == 0) {
            for (int c = 0; c < p.n_cand; ++c)
                if (!std::isfinite(p.q[c]) || std::fabs(p.q[c] - (c == best ? 1.0f : 0.0f)) > 1e-6f) {
                    std::fprintf(stderr, "greedy q[%d] = %g, expected a point mass at %d\n", c,
                                 (double) p.q[c], best);
                    rc = 1;
                }
            if (p.tokens[0] != p.cand[best]) {
                std::fprintf(stderr, "greedy token %d is not cand[%d] = %d\n", p.tokens[0], best, p.cand[best]);
                rc = 1;
            }
        }
        // sampling: q must be the softmax of the row (temperature 1), and the token the drawn index
        if (rc == 0) {
            // A non-argmax draw detects accidental integer truncation of the supplied uniform.
            const float u = 0.99f;
            strata::core::DFlash2Proposal s;
            if (!b.propose(0, ctx_rows, d_emb, 1.0f, /*greedy=*/false, &u, s, err)) {
                std::fprintf(stderr, "propose (sampling): %s\n", err.c_str());
                rc = 1;
            } else {
                float sum = 0.0f;
                for (int c = 0; c < s.n_cand; ++c) sum += std::exp(want_vals[(size_t) c] - want_vals[0]);
                int drawn = s.n_cand - 1;
                float cum = 0.0f;
                for (int c = 0; c < s.n_cand; ++c) {
                    const float q = std::exp(want_vals[(size_t) c] - want_vals[0]) / sum;
                    if (!std::isfinite(s.q[c]) || std::fabs(s.q[c] - q) > 1e-5f) {
                        std::fprintf(stderr, "sampling q[%d] = %g, expected softmax %g\n", c, (double) s.q[c],
                                     (double) q);
                        rc = 1;
                    }
                    cum += q;
                    if (drawn == s.n_cand - 1 && u < cum) drawn = c;
                }
                if (s.tokens[0] != s.cand[drawn]) {
                    std::fprintf(stderr, "sampling token %d is not cand[%d] = %d\n", s.tokens[0], drawn,
                                 s.cand[drawn]);
                    rc = 1;
                }
            }
        }
    }


    // ---- Q8_32 on-the-fly quantization (--dflash2-q8 all) overflow + parity check
    if (rc == 0) {
        strata::core::DFlash2Config q8_cfg = cfg;
        q8_cfg.q8_proj = true;
        q8_cfg.q8_codebook = true;
        strata::core::DFlash2Backend bq8;
        if (!bq8.load(q8_cfg, err)) {
            std::fprintf(stderr, "q8 load: %s\n", err.c_str());
            rc = 1;
        } else {
            bq8.set_target_head(head_fn, nullptr);
            if (!bq8.append_features(d_feats, ctx_rows, 0, 0, err)) {
                std::fprintf(stderr, "q8 append_features: %s\n", err.c_str());
                rc = 1;
            }
            strata::core::DFlash2Proposal pq8;
            if (rc == 0 && !bq8.propose(0, ctx_rows, d_emb, 1.0f, /*greedy=*/true, nullptr, pq8, err)) {
                std::fprintf(stderr, "q8 propose: %s\n", err.c_str());
                rc = 1;
            }
            if (rc == 0) {
                double sq = 0.0;
                for (int i = 1; i <= kH; ++i) sq += (double) i * i;
                const double rms = std::sqrt(sq / kH);
                std::vector<float> ph((size_t) bq8.slots() * kH);
                if (!bq8.copy_pred_hidden(ph.data(), err)) {
                    std::fprintf(stderr, "q8 copy_pred_hidden: %s\n", err.c_str());
                    rc = 1;
                } else {
                    double worst = 0.0;
                    for (int i = 0; i < kH; ++i) {
                        const double want = (double) (i + 1) / rms;
                        const double got = ph[(size_t) i];
                        if (!std::isfinite(got)) {
                            std::fprintf(stderr, "q8 draft row non-finite at %d\n", i);
                            rc = 1;
                            break;
                        }
                        worst = std::max(worst, std::fabs(got - want));
                    }
                    if (rc == 0 && worst > 2e-2) {
                        std::fprintf(stderr, "q8 draft row worst |diff| = %.6g > 2e-2\n", worst);
                        rc = 1;
                    }
                }
                if (rc == 0 && (pq8.n_slots != 1 || pq8.tokens[0] != p.tokens[0])) {
                    std::fprintf(stderr, "q8 greedy token mismatch: got %d want %d\n",
                                 pq8.n_slots > 0 ? pq8.tokens[0] : -1, p.tokens[0]);
                    rc = 1;
                }
            }
        }
    }

    cudaFree(d_emb);
    cudaFree(d_feats);
    if (rc == 0 && !test_q8_multiblock_parity()) rc = 1;
    if (rc == 0 && !test_q8_edge_cases()) rc = 1;
    if (rc == 0) std::puts("dflash2 overflow + q8_32 regression: ok");
    return rc;
}
