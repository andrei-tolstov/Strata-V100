// include/strata/kernels/cpu/numa.hpp - Dual-socket Linux NUMA topology, placement policies, and
// per-socket expert shard/mirror mapping for host-resident MoE execution.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels::cpu {

inline constexpr int kNoNumaNode = -1;

enum class NumaPolicy : uint8_t {
    Auto    = 0,
    Isolate = 1,
    Sharded = 2,
    Mirror  = 3,
};

enum class HostNumaMode : uint8_t {
    Isolate = 0,
    Sharded = 1,
    Mirror  = 2,
};

struct NumaNodeInfo {
    int node_id = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    std::vector<int> logical_cpus;
    std::vector<int> physical_cpus;
};

struct NumaTopology {
    std::vector<NumaNodeInfo> nodes;

    bool multi_node() const noexcept { return nodes.size() > 1; }
    size_t node_count() const noexcept { return nodes.size(); }
    int index_of(int node_id) const noexcept;
    const NumaNodeInfo* find(int node_id) const noexcept;
    int node_for_cpu(int cpu_id) const noexcept;
};

struct HostNumaNodePlan {
    int node_id = 0;
    uint32_t worker_threads = 0;
    std::vector<int> worker_cpus;
};

struct HostNumaShard {
    size_t offset = 0;
    size_t bytes = 0;
    int numa_node = kNoNumaNode;
};

struct HostNumaPlan {
    HostNumaMode mode = HostNumaMode::Isolate;
    int primary_node = 0;
    int service_cpu = -1;
    std::vector<HostNumaNodePlan> node_plans;
    std::vector<HostNumaShard> pinned_shards;
    /// True when the shards came from a per-node expert count (STRATA_NUMA_EXPERTS) instead of the free-RAM
    /// proportional split.  The mode is then always Sharded, and numa_blocks_gpu() restricts every host-to-GPU
    /// expert copy to blobs on the primary node (the GPU's own NUMA node).
    bool expert_counts = false;

    int node_of_offset(size_t offset) const noexcept;
};

/// Parses STRATA_NUMA_POLICY=auto|isolate|sharded|mirror (default Auto).
NumaPolicy parse_numa_policy(const char* value = nullptr) noexcept;
const char* numa_mode_name(HostNumaMode mode) noexcept;

/// Parses STRATA_NUMA_EXPERTS (comma/space separated non-negative counts, one per node, GPU node first; the last
/// listed node takes every remaining expert).  Empty result = unset or no valid number.
std::vector<uint32_t> parse_numa_expert_counts(const char* value = nullptr) noexcept;

/// Parses a single non-negative NUMA node id ([0, 1023]) from `value` (if non-null) or environment variable
/// `env_name`.  Returns kNoNumaNode (-1) when unset, empty, "auto"/"off"/"-1", or invalid.
int parse_numa_node(const char* env_name, const char* value = nullptr) noexcept;

/// Maps the first counts[i] arena blobs (in slot order, any blob sizes) onto nodes[i]; the LAST node takes the
/// remainder.  A zero count for node i < nodes.size()-1 yields no shard.  Returns shards covering [0, total)
/// exactly; empty when nothing can be placed.
std::vector<HostNumaShard> plan_expert_count_shards(const std::vector<uint64_t>& blob_sizes,
                                                    const std::vector<int>& nodes,
                                                    const std::vector<uint32_t>& counts,
                                                    uint64_t page_size = 0);

/// Parses a Linux sysfs-style NUMA hierarchy under `sys_base` (typically "/sys").
/// Exposed for synthetic multi-socket unit testing.
NumaTopology parse_numa_sysfs(const std::string& sys_base,
                              const std::vector<int>& allowed_cpus = {},
                              uint32_t max_usable_cpus = 0);

/// Samples the live host NUMA topology (single node 0 on non-Linux or systems without sysfs NUMA).
NumaTopology host_numa_topology();

/// Reads `<sys_base>/bus/pci/devices/<bus_id>/numa_node` (case-insensitive hex).
int parse_pci_device_numa_node(const std::string& sys_base, const std::string& pci_bus_id);
int gpu_numa_node_for_bus(const std::string& pci_bus_id);

/// Resolves NUMA placement and per-node CPU thread assignment.
/// `page_size == 0` uses the host's native page size (sysconf(_SC_PAGESIZE) on Linux, 4096 elsewhere).
HostNumaPlan plan_host_numa(const NumaTopology& topo, int gpu_node, uint64_t pinned_bytes,
                            uint32_t requested_threads, NumaPolicy policy, uint64_t page_size = 0);

/// Linux mbind / set_mempolicy / get_mempolicy wrappers (safe no-op returning false on non-Linux or seccomp refusal).
bool bind_memory_nodes(void* addr, size_t bytes, const std::vector<int>& nodes, bool move_pages = true) noexcept;
bool bind_pinned_shards(void* base, size_t bytes, const std::vector<HostNumaShard>& shards,
                        bool move_pages = true) noexcept;
int query_page_numa_node(const void* addr) noexcept;
/// Samples resident pages across each shard (first, last, and interior points) via get_mempolicy(MPOL_F_NODE|MPOL_F_ADDR).
/// Returns true when every sampled resident page lies on its shard's target NUMA node.  If `first_last_out` is non-null,
/// appends `{first_page_node, last_page_node}` per shard.
bool verify_numa_shards(const void* base, size_t bytes, const std::vector<HostNumaShard>& shards,
                        std::vector<std::pair<int, int>>* first_last_out = nullptr) noexcept;

/// RAII scope setting the calling thread's Linux MPOL_BIND policy and restoring its prior policy on exit.
class ScopedThreadMemPolicy {
public:
    explicit ScopedThreadMemPolicy(int node_id) noexcept;
    ~ScopedThreadMemPolicy() noexcept;
    ScopedThreadMemPolicy(const ScopedThreadMemPolicy&) = delete;
    ScopedThreadMemPolicy& operator=(const ScopedThreadMemPolicy&) = delete;
    bool active() const noexcept { return active_; }

private:
    bool active_ = false;
    bool captured_ = false;
    int prev_mode_ = -1;
    std::vector<unsigned long> prev_mask_;
};

/// Owns NUMA shard/mirror placement for a host expert buffer `[base, base + bytes)`.
struct NumaArenaPlacement {
    struct MirrorSlice {
        int node_id = kNoNumaNode;
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
    };

    HostNumaPlan plan;
    const uint8_t* base = nullptr;
    size_t bytes = 0;
    std::vector<MirrorSlice> mirrors;
    bool mbind_ok = false;

    NumaArenaPlacement() = default;
    ~NumaArenaPlacement();
    NumaArenaPlacement(const NumaArenaPlacement&) = delete;
    NumaArenaPlacement& operator=(const NumaArenaPlacement&) = delete;

    /// Returns which NUMA node holds `ptr` (for Sharded mode), or `plan.primary_node` / `kNoNumaNode`.
    int node_of_addr(const void* ptr) const noexcept;

    /// In Mirror mode, translates a primary-arena blob pointer to the local DRAM mirror on `worker_node`.
    const uint8_t* resolve_blob(const uint8_t* blob, int worker_node) const noexcept;
};

/// Applies `plan` to `[base, base + bytes)` (mbind Isolate/Sharded, or mbind + read-only mirrors for Mirror).
/// When `prebound` is true, the caller already applied `mbind(MPOL_BIND, flags=0)` on the fresh anonymous mapping
/// before faulting/pinning pages, so `mbind(..., MPOL_MF_MOVE)` is skipped.
std::unique_ptr<NumaArenaPlacement> place_expert_arena_numa(void* base, size_t bytes, const HostNumaPlan& plan,
                                                            bool create_mirrors = true, bool prebound = false);

/// The GPU gate: true when `blob_ptr` (inside a placed arena) may NOT be handed to the GPU.  Active only for a
/// placement built from expert counts that mbind applied (Sharded + expert_counts + mbind_ok); otherwise always
/// false, so the default placement never changes GPU behaviour.
bool numa_blocks_gpu(const NumaArenaPlacement* np, const void* blob_ptr) noexcept;

}  // namespace strata::kernels::cpu
