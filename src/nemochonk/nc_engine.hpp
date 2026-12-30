// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom, or 256 when prefill_borrow=true)
    bool prefill_borrow = false;        // --prefill auto[:N]: borrow tail of expert VRAM cache for prefill scratch
    int prefill_auto_max = 0;           // max borrowed prefill chunk (e.g. 8192 / 16384 / 32768; 0 = off)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true (--mtp-max-t N sets mtp_depth = N - 1)
    std::string dflash2_dir;            // --dflash2 DIR: optional DFlash2 block-diffusion drafter checkpoint dir
    int dflash2_block = 0;              // --dflash2-block N: block size override (0 = checkpoint default, 2..16)
    std::string dflash2_q8;             // --dflash2-q8 all|proj|codebook|off: on-the-fly Q8_32 quantization of DFlash2 weights
    int spec = 0;                       // --spec N: max verify window size (0 = auto, 1 = disable spec, 2..16 = cap)
    double spec_min_p = 0.0;            // --spec-min-p F: confidence gate truncating draft tails (0.0 = off)
    int64_t spec_long_ctx = 0;          // --spec-long-ctx N: long-context switch / cap threshold (0 = off)
    std::string hybrid_mode = "auto";   // --hybrid-mode auto|dflash2|mtp|long-ctx (when both --dflash2 and --mtp loaded)
    bool hybrid_mode_set = false;
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --suffix-draft N / --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..7)
    int lookup_chain = 0;               // --lookup-chain N: max suffix tokens chained after primary drafts (0..7)
    int lookup_chain_min = 3;           // --lookup-chain-min M: min match length for lookup-chain extension (>= 3)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    int kv_resident = 0;                // --kv-resident N: resident K/V slots per DSA layer in VRAM (0 = all in VRAM)
    int kv_numa_node = -1;              // --kv-numa-node N: Linux NUMA node for pinned host KV chunks (-1 = default)
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    bool   mmproj_cpu        = false;   // --mmproj-cpu / --vision-mode cpu: run vision encoder on CPU (0 VRAM)
    bool   mmproj_cpu_explicit = false; // an explicit --mmproj-cpu / --vision-mode was given: it outranks STRATA_MMPROJ_CPU
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string numa_policy;            // --numa-policy auto|isolate|sharded|mirror (default: NCX_NUMA_POLICY / STRATA_NUMA_POLICY)
    int numa_node = -1;                 // --numa-node N: primary NUMA node override (-1 = auto from GPU 0 PCI)
    int conv_cache_mib = 0;             // --conversation-cache-mib N: host-RAM conversation parking budget (0 = off)
    int conv_cache_slots = 12;          // --conversation-cache-slots N: max parked conversations in RAM
    int conv_cache_min_tokens = 1024;   // --conversation-cache-min-tokens N: min live tokens required to park
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t dflash2_drafted = 0;
    uint64_t dflash2_accepted = 0;
    uint64_t dflash2_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t chain_drafted = 0;
    uint64_t chain_accepted = 0;
    uint64_t chain_steps = 0;
    double dt_draft_ms = 0.0;
    double dt_run_ms = 0.0;
    double dt_commit_ms = 0.0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t prefill_borrows = 0;
    uint64_t kv_stream_lookups = 0;
    uint64_t kv_stream_misses = 0;
    uint64_t kv_stream_overflows = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        dflash2_drafted = dflash2_accepted = dflash2_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        chain_drafted = chain_accepted = chain_steps = 0;
        dt_draft_ms = dt_run_ms = dt_commit_ms = 0.0;
        elastic_borrows = elastic_returns = prefill_borrows = 0;
        kv_stream_lookups = kv_stream_misses = kv_stream_overflows = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool dflash2_loaded = false;
    int dflash2_block = 0;
    bool eprof_loaded = false;
    int kv_resident = 0;               // effective resident K/V slots per DSA layer (0 = all in VRAM)
    double kv_host_ram_gib = 0.0;      // max pinned host RAM for streamed K/V at max_ctx
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();
    size_t conv_cache_parked_count() const;
    size_t conv_cache_parked_bytes() const;
    int conv_cache_mib() const { return opts_.conv_cache_mib; }
    int conv_cache_slots() const { return opts_.conv_cache_slots; }
    int current_vram_experts() const;

    // Temporarily borrow tail of expert VRAM cache for a multi-chunk prefill of `total_tokens` (e.g. --serve).
    // Returns the active chunk size (>= max_chunk()); call end_prefill_borrow() when prefill finishes.
    int begin_prefill_borrow(int total_tokens, std::string& err);
    void end_prefill_borrow();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    bool has_dflash2() const { return placement_.dflash2_loaded; }
    int dflash2_block() const { return placement_.dflash2_block; }
    bool has_spec() const {
        return opts_.spec != 1 && (placement_.dflash2_loaded || placement_.mtp_loaded || opts_.lookup_min_match > 0);
    }

    // Unified speculative draft + verify step (supports DFlash2, MTP, Suffix Lookup, Lookup-Chain, and Hybrid DFlash2+MTP).
    bool step_spec_greedy(int last_token, std::vector<int>& out_tokens, std::string& err);
    bool step_spec_sample(int last_token, const NcSamplingParams& sp, std::mt19937_64& rng,
                          std::vector<int>& out_tokens, std::string& err);
    // Rolls back the last speculative step when the caller stops early (EOS / max_new / STOP / disconnect)
    // after consuming only `keep_accepted` of the accepted draft tokens (`0 <= keep_accepted < accepted`).
    // Synchronizes trunk KV/token map, GDP states, MTP KV, DFlash2 ring, saved hidden, cur_pos_, active_tokens_.
    bool truncate_last_spec(int keep_accepted, std::string& err);

    // Optional DFlash2 block-diffusion draft + target verification step (when dflash2_dir is loaded).
    bool step_dflash2_greedy(int last_token, std::vector<int>& out_tokens, std::string& err);
    bool step_dflash2_sample(int last_token, const NcSamplingParams& sp, std::mt19937_64& rng,
                             std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats();
    void sync_kv_stream_stats();
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool step_dflash2_impl(int last_token, const NcSamplingParams* sp, std::mt19937_64* rng,
                           std::vector<int>& out_tokens, std::string& err);
    bool step_spec_impl(int last_token, const NcSamplingParams* sp, std::mt19937_64* rng,
                        std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};

struct NcScopedPrefillBorrow {
    NcEngine& eng;
    int chunk = 1;
    bool active = false;
    NcScopedPrefillBorrow(NcEngine& e, int total_tokens, std::string& err) : eng(e) {
        chunk = std::max(1, eng.begin_prefill_borrow(total_tokens, err));
        active = (chunk > eng.max_chunk());
    }
    ~NcScopedPrefillBorrow() {
        if (active) eng.end_prefill_borrow();
    }
    NcScopedPrefillBorrow(const NcScopedPrefillBorrow&) = delete;
    NcScopedPrefillBorrow& operator=(const NcScopedPrefillBorrow&) = delete;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Parse `--prefill CHUNK|auto|auto:N` (analogous to Qwen4 `--prefill auto:32768`).
// Returns true on valid syntax; sets `out_borrow` and `out_auto_max` for `auto[:N]`,
// or sets `out_chunk` and clears `out_borrow` for a fixed integer chunk.
inline bool nc_parse_prefill_arg(const std::string& raw, int& out_chunk, bool& out_borrow, int& out_auto_max) {
    std::string v = raw;
    for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
    if (v == "auto") {
        out_borrow = true;
        int cap = 8192;
        if (const char* env_max = std::getenv("STRATA_PREFILL_AUTO_MAX"); env_max && *env_max) {
            char* endp = nullptr;
            long val = std::strtol(env_max, &endp, 10);
            if (!endp || *endp != '\0' || val < 256 || val > 65536) {
                std::fprintf(stderr, "[nc] warning: ignoring invalid STRATA_PREFILL_AUTO_MAX='%s' (expected 256..65536, using 8192)\n", env_max);
            } else {
                cap = (int)val;
            }
        }
        out_auto_max = std::min(cap, 65536);
        return true;
    }
    if (v.rfind("auto:", 0) == 0) {
        const std::string rest = v.substr(5);
        if (rest.empty()) return false;
        char* endp = nullptr;
        long val = std::strtol(rest.c_str(), &endp, 10);
        if (!endp || *endp != '\0' || val < 256 || val > 65536) return false;
        out_borrow = true;
        out_auto_max = (int)val;
        return true;
    }
    char* endp = nullptr;
    long val = std::strtol(v.c_str(), &endp, 10);
    if (v.empty() || !endp || *endp != '\0' || val < 0 || val > 65536) return false;
    out_borrow = false;
    out_auto_max = 0;
    out_chunk = (int)val;
    return true;
}

// Compute the largest borrowed prefill chunk T in (decode_tmax, min(want_tokens, auto_max)]
// whose required scratch bytes fit within `avail_borrow_bytes`.
// Searches on a 256-token grid (matching Qwen4 `biggest_lend_chunk`); returns `decode_tmax`
// when borrowing is unnecessary or no larger chunk fits.
template <typename BytesFn>
inline int nc_plan_prefill_borrow_chunk(int want_tokens, int decode_tmax, int auto_max,
                                        size_t avail_borrow_bytes, BytesFn&& bytes_for_t) {
    if (want_tokens <= decode_tmax || auto_max <= decode_tmax || avail_borrow_bytes == 0) {
        return decode_tmax;
    }
    const int target = std::min(want_tokens, auto_max);
    if (bytes_for_t(target) <= avail_borrow_bytes) {
        return target;
    }
    const int min_cand = ((decode_tmax + 256) / 256) * 256;
    if (min_cand > target || bytes_for_t(min_cand) > avail_borrow_bytes) {
        return decode_tmax;
    }
    int lo = min_cand / 256;
    int hi = target / 256;
    int best = min_cand;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        const int cand = mid * 256;
        if (bytes_for_t(cand) <= avail_borrow_bytes) {
            best = cand;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best > decode_tmax ? best : decode_tmax;
}

// Plan a global shared hot-expert pool across `n_layers` MoE layers on one GPU.
// Slots are laid out in a single contiguous VRAM arena ordered from globally hottest (offset 0)
// to globally coldest (tail), so both `--prefill auto:N` borrowing and `--elastic 1` VMM shrink
// evict the globally coldest slots evenly across all layers rather than zeroing the last layers.
// `layer_eprof[i]` may be nullptr (uniform fallback) or point to `n_experts` hit counts.
// `layer_weights` (optional, from STRATA_LAYER_WEIGHT / NCX_LAYER_WEIGHT) scales layer priority.
inline size_t nc_plan_global_expert_pool(int n_layers, int n_experts,
                                         const std::vector<size_t>& eb_bytes,
                                         size_t avail_bytes,
                                         const std::vector<const uint64_t*>& layer_eprof,
                                         const std::vector<double>& layer_weights,
                                         std::vector<int>& out_layer_slots,
                                         std::vector<std::vector<size_t>>& out_slot_offsets) {
    out_layer_slots.assign((size_t)n_layers, 0);
    out_slot_offsets.assign((size_t)n_layers, {});
    if (n_layers <= 0 || n_experts <= 0 || avail_bytes == 0 || (int)eb_bytes.size() != n_layers) return 0;

    size_t sum_eb = 0;
    for (int i = 0; i < n_layers; ++i) sum_eb += eb_bytes[(size_t)i];
    if (sum_eb == 0) return 0;

    const int uniform_slots = std::min(n_experts, (int)(avail_bytes / sum_eb));
    bool has_eprof = false;
    for (int i = 0; i < n_layers; ++i) {
        if (i < (int)layer_eprof.size() && layer_eprof[(size_t)i] != nullptr) {
            has_eprof = true;
            break;
        }
    }

    auto slot_stride = [](size_t eb) -> size_t {
        return (eb + 255u) & ~size_t(255u);
    };

    if (!has_eprof) {
        if (uniform_slots <= 0) return 0;
        for (int i = 0; i < n_layers; ++i) {
            out_layer_slots[(size_t)i] = uniform_slots;
            out_slot_offsets[(size_t)i].reserve((size_t)uniform_slots);
        }
        size_t off = 0;
        // Slot-major interleaved layout: rank 0 across all layers, then rank 1, ..., so tail eviction is uniform.
        for (int r = 0; r < uniform_slots; ++r) {
            for (int i = 0; i < n_layers; ++i) {
                const size_t st = slot_stride(eb_bytes[(size_t)i]);
                if (off + st <= avail_bytes) {
                    out_slot_offsets[(size_t)i].push_back(off);
                    off += st;
                } else {
                    out_layer_slots[(size_t)i] = std::min(out_layer_slots[(size_t)i], r);
                }
            }
        }
        return off;
    }

    // With eprof: compute per-layer descending sorted counts + global weighted score.
    struct Entry {
        int layer;
        int rank;
        double score;
    };
    std::vector<std::vector<uint64_t>> sorted_counts((size_t)n_layers);
    double max_known_score = 1.0;
    for (int i = 0; i < n_layers; ++i) {
        const double lw = (i < (int)layer_weights.size() && layer_weights[(size_t)i] > 0.0)
                        ? layer_weights[(size_t)i] : 1.0;
        auto& sc = sorted_counts[(size_t)i];
        sc.resize((size_t)n_experts, 0);
        if (i < (int)layer_eprof.size() && layer_eprof[(size_t)i] != nullptr) {
            std::copy_n(layer_eprof[(size_t)i], n_experts, sc.begin());
            std::sort(sc.begin(), sc.end(), std::greater<uint64_t>());
            if (!sc.empty()) max_known_score = std::max(max_known_score, (double)sc[0] * lw);
        }
    }
    // For layers without eprof (e.g. MTP MoE), synthesize a smooth descending curve at median scale
    // so they receive a fair share (~uniform_slots) without starving or hogging trunk layers.
    for (int i = 0; i < n_layers; ++i) {
        if (i >= (int)layer_eprof.size() || layer_eprof[(size_t)i] == nullptr) {
            auto& sc = sorted_counts[(size_t)i];
            for (int r = 0; r < n_experts; ++r) {
                sc[(size_t)r] = (uint64_t)std::max(1.0, max_known_score * 0.25 / (double)(r + 1));
            }
        }
    }

    // Safety floor so every layer keeps at least min_floor slots (if budget allows).
    const int min_floor = std::min(uniform_slots, std::max(1, std::min(16, uniform_slots / 4)));
    size_t used_b = 0;
    for (int i = 0; i < n_layers; ++i) {
        const size_t st = slot_stride(eb_bytes[(size_t)i]);
        for (int r = 0; r < min_floor; ++r) {
            if (used_b + st <= avail_bytes) {
                out_layer_slots[(size_t)i]++;
                used_b += st;
            }
        }
    }

    std::vector<Entry> candidates;
    candidates.reserve((size_t)n_layers * (size_t)n_experts);
    for (int i = 0; i < n_layers; ++i) {
        const double lw = (i < (int)layer_weights.size() && layer_weights[(size_t)i] > 0.0)
                        ? layer_weights[(size_t)i] : 1.0;
        for (int r = out_layer_slots[(size_t)i]; r < n_experts; ++r) {
            candidates.push_back({i, r, (double)sorted_counts[(size_t)i][(size_t)r] * lw});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Entry& a, const Entry& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer < b.layer;
    });
    for (const auto& c : candidates) {
        if (out_layer_slots[(size_t)c.layer] >= n_experts) continue;
        const size_t st = slot_stride(eb_bytes[(size_t)c.layer]);
        if (used_b + st <= avail_bytes) {
            out_layer_slots[(size_t)c.layer]++;
            used_b += st;
        }
    }

    // Build final rank-ordered global layout: all chosen (layer, rank) sorted by score DESC
    // (tie-break rank ASC, layer ASC). Within each layer, rank 0..k-1 have strictly increasing offsets.
    std::vector<Entry> chosen;
    chosen.reserve((size_t)n_layers * (size_t)std::max(1, uniform_slots));
    for (int i = 0; i < n_layers; ++i) {
        const double lw = (i < (int)layer_weights.size() && layer_weights[(size_t)i] > 0.0)
                        ? layer_weights[(size_t)i] : 1.0;
        out_slot_offsets[(size_t)i].reserve((size_t)out_layer_slots[(size_t)i]);
        for (int r = 0; r < out_layer_slots[(size_t)i]; ++r) {
            chosen.push_back({i, r, (double)sorted_counts[(size_t)i][(size_t)r] * lw});
        }
    }
    std::stable_sort(chosen.begin(), chosen.end(), [](const Entry& a, const Entry& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer < b.layer;
    });
    size_t off = 0;
    for (const auto& c : chosen) {
        out_slot_offsets[(size_t)c.layer].push_back(off);
        off += slot_stride(eb_bytes[(size_t)c.layer]);
    }
    return off;
}

// Synchronize a single MoE layer's resident VRAM slot count after elastic VMM unmap/remap.
// Clamps `new_sl` against `max_slots` and all mapping vector sizes (handles mixed-format safetensors
// where `slot_to_expert.size() < planned slots`), evicts shrunk slots, and marks newly remapped slots empty (-1).
inline int nc_sync_elastic_layer_slots(
    int& vram_slots,
    int max_slots,
    const std::vector<uint8_t*>& slot_ptrs,
    const uint8_t* pool_base,
    size_t layer_off_b,
    size_t eb_tot,
    size_t mapped_b,
    std::vector<int>& slot_to_expert,
    std::vector<int>& expert_to_slot,
    std::vector<uint64_t>& slot_last_use) {
    int cap = max_slots;
    cap = std::min<int>(cap, (int)slot_to_expert.size());
    cap = std::min<int>(cap, (int)slot_last_use.size());
    if (!slot_ptrs.empty()) cap = std::min<int>(cap, (int)slot_ptrs.size());
    if (cap < 0) cap = 0;

    int new_sl = 0;
    if (!slot_ptrs.empty() && pool_base && eb_tot > 0) {
        while (new_sl < cap) {
            const size_t off = (size_t)(slot_ptrs[(size_t)new_sl] - pool_base);
            if (off + eb_tot > mapped_b) break;
            ++new_sl;
        }
    } else if (mapped_b > layer_off_b && eb_tot > 0) {
        new_sl = (int)std::min<uint64_t>((uint64_t)cap, (uint64_t)((mapped_b - layer_off_b) / eb_tot));
    }
    new_sl = std::clamp(new_sl, 0, cap);
    const int cur_sl = std::clamp(vram_slots, 0, cap);

    if (new_sl < cur_sl) {
        for (int s = new_sl; s < cur_sl; ++s) {
            const int e = slot_to_expert[(size_t)s];
            if (e >= 0 && (size_t)e < expert_to_slot.size()) {
                expert_to_slot[(size_t)e] = -1;
            }
            slot_to_expert[(size_t)s] = -1;
            slot_last_use[(size_t)s] = 0;
        }
    } else if (new_sl > cur_sl) {
        // Newly remapped slots have uninitialized VRAM contents; keep them marked empty (-1) until refilled/promoted.
        for (int s = cur_sl; s < new_sl; ++s) {
            const int e = slot_to_expert[(size_t)s];
            if (e >= 0 && (size_t)e < expert_to_slot.size() && expert_to_slot[(size_t)e] == s) {
                expert_to_slot[(size_t)e] = -1;
            }
            slot_to_expert[(size_t)s] = -1;
            slot_last_use[(size_t)s] = 0;
        }
    }
    vram_slots = new_sl;
    return new_sl;
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
