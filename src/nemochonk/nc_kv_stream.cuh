// engine/src/nemochonk/nc_kv_stream.cuh - KV streaming (--kv-resident) residency map and chunked UVA host backing.
//
// Authoritative K/V for a streamed DSA layer live in pinned, device-mapped host RAM organized as fixed
// 4096-token chunks (kNcKvHostChunkTokens), so under --vram-elastic host RAM grows progressively with context
// alongside VMM-backed VRAM slots (capped at resident_cap = --kv-resident).
//
// All device tables live at fixed addresses so CUDA Graph capture (--cuda-graph 1) works unchanged:
//   - pos_to_slot[max_ctx]:     logical token pos -> VRAM slot [0..active_slots), or -1 (not resident)
//   - slot_to_pos[resident_cap]: VRAM slot -> logical token pos, or -1 (free)
//   - slot_stamp[resident_cap]:  resolve epoch that last touched this slot
//   - slot_ref[resident_cap]:    CLOCK second-chance reference bit
//   - miss_pos / miss_slot:      scratch arrays for misses in one resolve call
//   - ctl[16]:                   [0]=epoch, [1]=hand, [2]=last_misses, [3]=overflow,
//                                [4..5]=u64 total_misses, [6..7]=u64 total_lookups,
//                                [8..9]=u64 total_calls, [10]=active_slots
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::nemochonk {

enum class NcKvType : uint8_t;

inline constexpr int kNcKvHostChunkShift  = 12;
inline constexpr int kNcKvHostChunkTokens = 1 << kNcKvHostChunkShift;  // 4096 tokens per pinned host chunk
inline constexpr int kNcKvHostChunkMask   = kNcKvHostChunkTokens - 1;
inline constexpr int kNcKvResidentMin     = 4096;  // >= 2 * dsa_topk (2048), aligns with default --kv-init 4096
inline constexpr int kNcKvCtlInts         = 16;

inline constexpr int kNcKvCtlEpoch        = 0;
inline constexpr int kNcKvCtlHand         = 1;
inline constexpr int kNcKvCtlLastMisses   = 2;
inline constexpr int kNcKvCtlOverflow     = 3;
inline constexpr int kNcKvCtlTotMissLo    = 4;
inline constexpr int kNcKvCtlTotLookLo    = 6;
inline constexpr int kNcKvCtlTotCallLo    = 8;
inline constexpr int kNcKvCtlActiveSlots  = 10;

/// Lightweight POD view passed to CUDA kernels (fixed device addresses).
struct NcKvStreamMap {
    int32_t* pos_to_slot = nullptr;   // [max_ctx]
    int32_t* slot_to_pos = nullptr;   // [resident_cap]
    int32_t* slot_stamp  = nullptr;   // [resident_cap]
    int32_t* slot_ref    = nullptr;   // [resident_cap]
    int32_t* miss_pos    = nullptr;   // [resident_cap]
    int32_t* miss_slot   = nullptr;   // [resident_cap]
    int32_t* ctl         = nullptr;   // [kNcKvCtlInts]
    uint8_t* const* d_host_k_chunks = nullptr;  // [max_chunks] device UVA pointers
    uint8_t* const* d_host_v_chunks = nullptr;  // [max_chunks] device UVA pointers
    int max_ctx      = 0;
    int resident_cap = 0;
    int max_chunks   = 0;
};

struct NcKvStreamCounters {
    uint64_t misses   = 0;
    uint64_t lookups  = 0;
    uint64_t calls    = 0;
    bool     overflow = false;
};

/// Owns the pinned host chunks for one streamed DSA layer (device arrays are owned by GpuCtx::dev_ptrs).
struct NcKvStreamState {
    NcKvStreamMap map{};
    uint8_t** d_host_k_table = nullptr;  // mutable device pointer table backing map.d_host_k_chunks
    uint8_t** d_host_v_table = nullptr;  // mutable device pointer table backing map.d_host_v_chunks
    std::vector<void*> host_k_ptrs;      // host pointers for cudaFreeHost / munmap / memcpy
    std::vector<void*> host_v_ptrs;      // host pointers for cudaFreeHost / munmap / memcpy
    std::vector<uint8_t> host_chunk_mmap;// 1 if chunk was allocated via mmap+cudaHostRegister (Linux NUMA)
    std::vector<uint8_t*> dev_k_ptrs;    // device UVA pointers mirrored into d_host_k_table
    std::vector<uint8_t*> dev_v_ptrs;    // device UVA pointers mirrored into d_host_v_table
    int active_slots     = 0;            // currently mapped VRAM slots (init_tok..resident_cap)
    int allocated_chunks = 0;            // number of pinned host chunks currently allocated
    size_t row_bytes     = 0;

    NcKvStreamState() = default;
    ~NcKvStreamState() { free_all_host_chunks(); }
    NcKvStreamState(const NcKvStreamState&) = delete;
    NcKvStreamState& operator=(const NcKvStreamState&) = delete;
    NcKvStreamState(NcKvStreamState&& o) noexcept
        : map(o.map),
          d_host_k_table(o.d_host_k_table),
          d_host_v_table(o.d_host_v_table),
          host_k_ptrs(std::move(o.host_k_ptrs)),
          host_v_ptrs(std::move(o.host_v_ptrs)),
          host_chunk_mmap(std::move(o.host_chunk_mmap)),
          dev_k_ptrs(std::move(o.dev_k_ptrs)),
          dev_v_ptrs(std::move(o.dev_v_ptrs)),
          active_slots(o.active_slots),
          allocated_chunks(o.allocated_chunks),
          row_bytes(o.row_bytes) {
        o.map = {};
        o.d_host_k_table = nullptr;
        o.d_host_v_table = nullptr;
        o.active_slots = 0;
        o.allocated_chunks = 0;
        o.row_bytes = 0;
    }
    NcKvStreamState& operator=(NcKvStreamState&& o) noexcept {
        if (this != &o) {
            free_all_host_chunks();
            map = o.map;
            d_host_k_table = o.d_host_k_table;
            d_host_v_table = o.d_host_v_table;
            host_k_ptrs = std::move(o.host_k_ptrs);
            host_v_ptrs = std::move(o.host_v_ptrs);
            host_chunk_mmap = std::move(o.host_chunk_mmap);
            dev_k_ptrs = std::move(o.dev_k_ptrs);
            dev_v_ptrs = std::move(o.dev_v_ptrs);
            active_slots = o.active_slots;
            allocated_chunks = o.allocated_chunks;
            row_bytes = o.row_bytes;
            o.map = {};
            o.d_host_k_table = nullptr;
            o.d_host_v_table = nullptr;
            o.active_slots = 0;
            o.allocated_chunks = 0;
            o.row_bytes = 0;
        }
        return *this;
    }

    void free_host_chunks_from(int keep_chunks) {
        if (keep_chunks < 0) keep_chunks = 0;
        const size_t chunk_bytes = (size_t)kNcKvHostChunkTokens * row_bytes;
        for (int c = keep_chunks; c < (int)host_k_ptrs.size(); ++c) {
            const bool is_mmap = ((size_t)c < host_chunk_mmap.size() && host_chunk_mmap[(size_t)c] != 0);
            auto free_one = [&](void*& p) {
                if (!p) return;
#if defined(__linux__)
                if (is_mmap && chunk_bytes > 0) {
                    (void)cudaHostUnregister(p);
                    munmap(p, chunk_bytes);
                } else
#endif
                {
                    cudaFreeHost(p);
                }
                p = nullptr;
            };
            free_one(host_k_ptrs[(size_t)c]);
            free_one(host_v_ptrs[(size_t)c]);
            if ((size_t)c < host_chunk_mmap.size()) host_chunk_mmap[(size_t)c] = 0;
            if ((size_t)c < dev_k_ptrs.size()) dev_k_ptrs[(size_t)c] = nullptr;
            if ((size_t)c < dev_v_ptrs.size()) dev_v_ptrs[(size_t)c] = nullptr;
        }
        if (allocated_chunks > keep_chunks) allocated_chunks = keep_chunks;
    }

    void free_all_host_chunks() {
        free_host_chunks_from(0);
        host_k_ptrs.clear();
        host_v_ptrs.clear();
        host_chunk_mmap.clear();
        dev_k_ptrs.clear();
        dev_v_ptrs.clear();
        allocated_chunks = 0;
    }
};

/// Reset residency tables (all pos_to_slot=-1, slot_to_pos=-1, stamps/refs/counters=0) and set active_slots.
void nc_kv_stream_reset(const NcKvStreamMap& m, int active_slots, cudaStream_t stream);

/// Update ctl[kNcKvCtlActiveSlots] on device (e.g. after elastic VMM grow/shrink).
void nc_kv_stream_set_active_slots(int32_t* ctl, int active_slots, cudaStream_t stream);

/// Mark [0, n_tokens) as identity-resident (pos_to_slot[p]=p, slot_to_pos[p]=p, slot_ref[p]=1)
/// after restoring a parked conversation directly into VRAM slots.
void nc_kv_stream_mark_identity(const NcKvStreamMap& m, int n_tokens, cudaStream_t stream);

/// Append K and V for T tokens starting at pos_start (or *d_pos_start when non-null):
/// always writes the authoritative pinned host chunk, and writes VRAM slot if already resident
/// or if pos < active_slots && slot_to_pos[pos] == -1 (Phase 1 identity auto-fill).
void nc_kv_cache_append_streamed(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 void* k_cache, void* v_cache,
                                 const NcKvStreamMap& m,
                                 int pos_start, int T, int head_dim, cudaStream_t stream,
                                 NcKvType kv_type,
                                 const int32_t* d_pos_start = nullptr);

/// Reset only the telemetry counters (misses/lookups/calls/overflow) without touching residency or hand/epoch.
void nc_kv_stream_reset_counters(int32_t* ctl, cudaStream_t stream);

/// Resolve logical token indices in `idx_buf[0 .. n_idx-1]` into resident VRAM slot indices in-place.
/// Misses trigger parallel CLOCK eviction over [0, ctl[kNcKvCtlActiveSlots]) and zero-copy UVA PCIe fetch
/// from pinned host chunks into k_cache / v_cache. Capturable in CUDA Graphs.
void nc_kv_stream_resolve(const NcKvStreamMap& m,
                          void* k_cache, void* v_cache,
                          int32_t* idx_buf, int n_idx,
                          size_t row_bytes, cudaStream_t stream);

/// Optimistic prefill resolve: if the total unique keys in `idx_buf[0 .. n_idx-1]` exceed
/// `ctl[kNcKvCtlActiveSlots]`, rolls back without modifying `idx_buf` or evicting any slot
/// and returns false so the caller can fall back to smaller tiles (`max_resolve_t`).
/// Otherwise resolves in-place, fetches misses, and returns true.
bool nc_kv_stream_try_resolve(const NcKvStreamMap& m,
                              void* k_cache, void* v_cache,
                              int32_t* idx_buf, int n_idx,
                              size_t row_bytes, cudaStream_t stream);

/// Synchronous read of streaming counters (for stats / diagnostics / tests).
NcKvStreamCounters nc_kv_stream_read_counters(const NcKvStreamMap& m, int dev_id);

}  // namespace strata::nemochonk
