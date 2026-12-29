// include/strata/kernels/loop_adapter.hpp - Looped Qwen3.8-Flash-Next / Qwen4-35B-A3B recurrent core adapter.
//
// Opt-in (--loop-adapter <ckpt.safetensors> [--loop-passes N]): when unloaded, zero overhead and byte-identical
// to stock Strata. Supports:
//   * Legacy / alesha-v3 gated_workspace adapters (HCWorkspaceEntry + HCCrossPassMixer + 13 projection LoRAs +
//     GDN value-head tiling + sparse mixers + zero-LoRA skip + optional delta_rms_match).
//   * Official Strata `strata_dual_coda_loop_v1` (Qwen4-35B-A3B-Loop.safetensors): anchor entry, SiLU diff mixer,
//     block-output kAttn/kMlp LoRAs, universal/compact coda selection, and sticky </think> cd_omega gating.
//   * Open-Channel v4 MLX bundles (sliderforthewin v2.2 & rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B):
//     `loop_adapter_mlx.safetensors` + `.json`, `delta_rms_match`, `s_hat_mode`, `cache_policy: "commit_p1"`
//     (1x KV/GDN memory), and zero-parameter 4-stream HC pairwise unit-residual syndrome adaptive early-exit.
//   * Optional B2+ pullback extrapolation (`--loop-pullback b2plus|c0,c1,c2,c3`) and thinking-gated LoopCD-Hidden.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels {

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kAttn = 13,   ///< strata_dual_coda_loop_v1: hidden -> r -> hidden delta on token-mixer output
    kMlp = 14,    ///< strata_dual_coda_loop_v1: hidden -> r -> hidden delta on MoE block output
    kCount = 15,
};

enum class LoopCachePolicy : int {
    kMultiPass = 0,  ///< Distinct GDN/QSA state slots for each extra core pass p = 1..T-1
    kCommitP1 = 1,   ///< 1x Pass-1 anchor cache: only pass 0 commits permanent KV/GDN state; passes 1..T-1 use snapshots
};

/// `think_start_id` sentinel selecting sticky-close gating for `strata_dual_coda_loop_v1`:
/// per-token flag becomes 1 from the first `</think>` token (inclusive) to end of sequence.
constexpr int32_t kLoopStickyClose = -2;

/// Default calibrated 4-stream HC syndrome thresholds for `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`.
constexpr float kLoopDefaultTauP1 = 2.536153f;
constexpr float kLoopDefaultTauP2 = 2.607781f;

/// Default B2+ pullback coefficients (HanaLLM/looped-qwen4-b2plus-notes, fitted at T=2).
constexpr float kLoopB2Plus[4] = {-0.380894f, -0.435584f, -0.400372f, -0.216942f};

struct LoopLoraPair {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [out_dim, rank] FP32 row-major (alpha/rank * pass_gate pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoopStep {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..(core_end-core_start-1) on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (allocated in SessionState::gdn_state)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (allocated in SessionState::qsa_states)
    bool save_anchor_before = false;   ///< true before core_start on pass 0 when stage starts at core_start
    bool save_anchor_after = false;    ///< true after prelude end (layer == core_start - 1)
    bool save_mprev_after = false;     ///< true after core_end - 1 on every pass
    bool run_workspace_entry = false;  ///< true before core_step == 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< true before core_step on pass >= 1 when that step has a mixer
    bool materialize_after = false;    ///< true if R must be materialized at end of this step
    bool pending_before = false;       ///< true if previous step left a deferred FFN write
};

struct LoopModelDims {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t hc = 0;
    int64_t ssm_conv_channels = 0;
    int64_t ssm_value_dim = 0;
    int64_t ssm_v_heads = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_expert = 0;
    int64_t n_ff = 0;
    int64_t ssm_k_heads = 0;           ///< optional; if 0, inferred from (ssm_conv_channels - ssm_value_dim) / (2 * dv)
};

struct LoopLoadOptions {
    std::string coda_sel = "universal";  ///< "universal" | "compact" (strata_dual_coda_loop_v1)
    bool cd_thinking = false;            ///< --loop-cd-thinking: gate LoopCD-Hidden to <think>...</think>
    int32_t think_start_id = 248068;     ///< <think> special token ID
    int32_t think_end_id = 248069;       ///< </think> special token ID
    int adaptive_override = -1;          ///< -1: follow adapter JSON; 0: force off; 1: force on
    bool adaptive_spec = false;          ///< --loop-adaptive-spec: allow MTP/Suffix/Chain with adaptive T=1..max_t
    bool tau_p1_set = false;
    bool tau_p2_set = false;
    float tau_p1 = kLoopDefaultTauP1;
    float tau_p2 = kLoopDefaultTauP2;
    std::string pullback_spec;           ///< "" = off, "b2plus", or "c0,c1,c2,c3"
};

struct LoopAdaptiveSnapshot {
    uint64_t p1 = 0;
    uint64_t p2 = 0;
    uint64_t p3 = 0;
    uint64_t total() const { return p1 + p2 + p3; }
    double avg_passes() const {
        const uint64_t n = total();
        return n > 0 ? (double) (p1 + 2 * p2 + 3 * p3) / (double) n : 0.0;
    }
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = off, 2+ = looped)
    int core_start = 16;           ///< inclusive
    int core_end = 32;             ///< exclusive
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = 3;                 ///< checkpoint trained T_max (for slot clamping)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    bool cd_thinking = false;      ///< --loop-cd-thinking
    int32_t think_start_id = 248068;
    int32_t think_end_id = 248069;
    int64_t n_layers = 48;
    int64_t n_embd = 2560;
    int64_t hc = 4;
    int64_t hc_dim = 10240;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    int zero_loras_skipped = 0;
    int active_mixers = 0;
    uint64_t adapter_hash = 0;
    std::string mode = "gated_workspace";
    std::string ckpt_path;

    // strata_dual_coda_loop_v1 (Qwen4-35B-A3B-Loop.safetensors)
    bool dual_coda = false;
    std::string coda_sel = "universal";
    std::vector<float> coda_cd;    ///< meta.cd_omega, clamped to [0, 1], one per coda layer

    // Open-Channel v4 (sliderforthewin v2.2 & rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B)
    bool delta_rms_match = false;  ///< RMS-match low-rank deltas per HC stream + tanh gates
    bool s_hat_rms_match = false;  ///< true: rms_match(ns, anchor); false: ns * rms(anchor) (mul_ref_rms)
    LoopCachePolicy cache_policy = LoopCachePolicy::kMultiPass;
    bool adaptive = false;         ///< 4-stream HC syndrome early-exit (requires commit_p1 && num_passes == 3)
    bool adaptive_spec = false;    ///< --loop-adaptive-spec: allow speculative windows T > 1 in adaptive mode
    float tau_p1 = kLoopDefaultTauP1;
    float tau_p2 = kLoopDefaultTauP2;

    // Optional B2+ pullback extrapolation at coda entry: R += c_s * (R - m_prev)
    bool pullback = false;
    float pull_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    bool loaded() const { return is_loaded && num_passes >= 2; }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }
    bool commit_p1() const { return loaded() && cache_policy == LoopCachePolicy::kCommitP1; }
    bool uses_adaptive() const { return commit_p1() && adaptive && num_passes == 3; }
    bool uses_adaptive_spec() const { return uses_adaptive() && adaptive_spec; }
    bool needs_separate_m0() const { return loaded() && !dual_coda && num_passes > 2 && cd_omega != 0.0f; }

    /// Non-zero identity digest covering adapter weights, pass count, core/coda range, cd_omega, cache policy,
    /// adaptive thresholds, and pullback coefficients (0 if unloaded).
    uint64_t identity_hash() const;

    /// True if `core_step` (0..core_len-1) has an active cross-pass mixer.
    bool has_mixer(int core_step) const;

    /// Lookup pre-folded LoRA for `(pass, physical_layer, target)`. Returns null if absent.
    const LoopLoraPair* lora(int pass, int64_t layer, LoopTarget target) const;

    /// True if any LoRA is attached for `(pass, physical_layer)` on the given target.
    bool has_lora(int pass, int64_t layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }

    /// True if any GDN LoRA (qkv/z/a/b/out) is active on `(pass, layer)`.
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kGdnQkv) || has_lora(pass, layer, LoopTarget::kGdnZ) ||
               has_lora(pass, layer, LoopTarget::kGdnA) || has_lora(pass, layer, LoopTarget::kGdnB) ||
               has_lora(pass, layer, LoopTarget::kGdnOut);
    }

    /// True if any shared-expert LoRA (gate/up/down) is active on `(pass, layer)`.
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

/// Global loaded loop adapter (unloaded by default).
const LoopAdapter& loop_adapter();

/// Set dual-coda selection ("universal" | "compact") prior to calling the legacy 6-arg `loop_adapter_load`.
void loop_adapter_set_coda(const std::string& sel);

/// Load adapter checkpoint (`.safetensors` + optional sibling `.json`), pre-fold all pass gates for
/// `num_passes` (`0` = auto: `3` when adaptive is enabled by manifest or options, else `2`), and upload FP32 weights
/// + tiny fixed scratch buffers to the current CUDA device.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, const LoopModelDims& dims,
                       const LoopLoadOptions& opts, std::string& summary, std::string& err);

/// Convenience overload with default `LoopLoadOptions`.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, const LoopModelDims& dims,
                       std::string& summary, std::string& err);

/// Replicate the loaded loop adapter onto the current CUDA device (for `--layer-split` multi-GPU stages).
/// No-op if unloaded or already present on the current device. Verifies file hash matches the primary load.
bool loop_adapter_replicate(std::string& err);

/// Free GPU memory held by the global loop adapter (safe to call on shutdown; not concurrent with inference).
void loop_adapter_free();

/// Record and inspect adaptive early-exit pass distribution counters.
void loop_adaptive_record(int passes_used);
LoopAdaptiveSnapshot loop_adaptive_stats();
void loop_adaptive_reset_stats();

/// Advance thinking-span state by one token.
inline bool loop_think_step(bool in_thinking, int64_t token, int32_t think_start_id, int32_t think_end_id) {
    if (think_start_id == kLoopStickyClose) return in_thinking || token == (int64_t) think_end_id;
    if (token == (int64_t) think_start_id) return true;
    if (token == (int64_t) think_end_id) return false;
    return in_thinking;
}

/// Thinking-span state after consuming `tokens[0 .. n-1]` from initial state `in_thinking`.
template <class Token>
inline bool loop_think_state_after(const Token* tokens, int64_t n, int32_t think_start_id, int32_t think_end_id,
                                   bool in_thinking = false) {
    if (tokens == nullptr || n <= 0 || (think_start_id < 0 && think_start_id != kLoopStickyClose) ||
        think_end_id < 0 || think_start_id == think_end_id)
        return in_thinking;
    bool s = in_thinking;
    for (int64_t i = 0; i < n; ++i) s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
    return s;
}

/// Fill `omega_out[0 .. n-1]` with per-token LoopCD weights or dual-coda after-</think> flags (0.0 / 1.0).
template <class Token>
inline bool loop_cd_fill_omega(const Token* tokens, int64_t n, float omega, bool cd_thinking, int32_t think_start_id,
                               int32_t think_end_id, bool in_thinking, float* omega_out) {
    if (n <= 0 || omega_out == nullptr) return in_thinking;
    bool s = in_thinking;
    if (think_start_id == kLoopStickyClose && think_end_id >= 0) {
        for (int64_t i = 0; i < n; ++i) {
            s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
            omega_out[i] = s ? 1.0f : 0.0f;
        }
        return s;
    }
    if (!cd_thinking || think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id) {
        for (int64_t i = 0; i < n; ++i) omega_out[i] = omega;
        return s;
    }
    for (int64_t i = 0; i < n; ++i) {
        s = loop_think_step(s, (int64_t) tokens[i], think_start_id, think_end_id);
        omega_out[i] = s ? omega : 0.0f;
    }
    return s;
}

/// Reference CPU implementation of the zero-parameter H-stream HC pairwise unit-residual syndrome:
///   u_a = h_a / sqrt(||h_a||_2^2 + 1e-12),  syndrome = H - ||sum_a u_a||_2^2 / H.
inline float loop_compute_hc_syndrome_cpu(const float* row, int64_t hc, int64_t n_embd) {
    if (row == nullptr || hc <= 0 || n_embd <= 0) return 0.0f;
    std::vector<double> inv_norm((size_t) hc, 0.0);
    for (int64_t c = 0; c < hc; ++c) {
        const float* s = row + c * n_embd;
        double ss = 0.0;
        for (int64_t j = 0; j < n_embd; ++j) ss += (double) s[j] * (double) s[j];
        inv_norm[(size_t) c] = 1.0 / std::sqrt(ss + 1e-12);
    }
    double sum_sq = 0.0;
    for (int64_t j = 0; j < n_embd; ++j) {
        double acc = 0.0;
        for (int64_t c = 0; c < hc; ++c) acc += (double) row[c * n_embd + j] * inv_norm[(size_t) c];
        sum_sq += acc * acc;
    }
    return (float) ((double) hc - sum_sq / (double) hc);
}

/// Does a step's output feed a DFlash2 tap? Outside the core only pass 0 runs; inside it the last pass is final.
inline bool loop_tap_pass(const LoopStep& s, const LoopAdapter& la, bool bypass = false) {
    if (!la.loaded() || bypass) return true;
    const bool core = s.layer >= la.core_start && s.layer < la.core_end;
    return core ? s.pass == la.num_passes - 1 : s.pass == 0;
}

/// Number of extra GDN / QSA state slots needed for `[layer_lo, layer_hi)` when loop adapter is loaded.
/// Returns 0 when `cache_policy == kCommitP1` (1x anchor cache).
int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);
int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval);

/// Build the ordered execution schedule for `[layer_lo, layer_hi)`.
/// When unloaded or `bypass == true`, returns `[layer_lo, ..., layer_hi - 1]` with `pass = 0`.
std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass = false);

/// Anchor-grounded 4-stream HCWorkspaceEntry for `pass_idx = pass - 1` (`0 .. T-2`).
/// For `dual_coda`, copies `anchor` to `R_out`.
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

/// 4-stream HCCrossPassMixer for `pass_idx = pass - 1`, `core_step = 0 .. core_len - 1`.
/// No-op when `core_step` has no mixer (sparse mixer checkpoints).
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

/// Add LoRA delta `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with arbitrary input/output row strides.
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream);

/// Same as `loop_lora_add`, reading IEEE FP16 (`uint16_t`) activations `x_f16`.
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream);

/// `strata_dual_coda_loop_v1` block-output LoRA (`kAttn` / `kMlp`): on coda layers scales delta of row `t` by
/// `flag[t] > 0.5 ? coda_cd[layer - core_end] : 1.0`.
void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag);

/// Batched GDN alpha/beta epilogue for `n_tok` rows.
void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// Optional ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]` when `omega != 0.0f`.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

/// CUDA-graph-safe per-token ratio-preserving LoopCD-Hidden on `[n_tok, hc_dim]`.
void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream);

/// Optional B2+ pullback extrapolation on `[n_tok, hc_dim]` at coda entry: `R_out = R_cur + c_s * (R_cur - m_prev)`.
void loop_pullback(const float* R_cur, const float* m_prev, float* R_out, int n_tok, void* stream);

/// Zero-parameter 4-stream HC pairwise unit-residual syndrome on `[n_tok, hc_dim]` -> `syn_out[n_tok]` (FP32).
void loop_hc_syndrome(const float* R, float* syn_out, int n_tok, void* stream);

/// Copy rows `t` where `mask[t] != 0` from `src` to `dst` (both `[n_tok, hc_dim]` FP32, `mask` is device/mapped `[n_tok]`).
void loop_copy_masked_rows(const float* src, float* dst, const uint8_t* mask, int n_tok, void* stream);

}  // namespace strata::kernels
