// src/nemochonk/ncx/ncx_numa.hpp - Linux NUMA placement for ncx host expert RAM tiers (pinned & pageable).
//
// Reuses Strata-V100's strata::kernels::cpu NUMA primitives (include/strata/kernels/cpu/numa.hpp):
//   - Automatic GPU PCI NUMA node detection (cudaDeviceGetPCIBusId -> /sys/bus/pci/devices/<bus>/numa_node)
//   - Explicit single-node override via NCX_NUMA_NODE=<id> (or --numa-node <id>)
//   - Uneven per-node expert-count sharding via STRATA_NUMA_EXPERTS=<n0,n1,...> (GPU node first)
//   - Safe no-op on single-socket systems, Windows, or when mbind/set_mempolicy is blocked.
#pragma once

#include "strata/kernels/cpu/numa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ncx {

struct NumaConfig {
    bool enabled = false;
    int gpu_node = strata::kernels::cpu::kNoNumaNode;
    int target_node = strata::kernels::cpu::kNoNumaNode;
    std::vector<int> node_order;          // GPU node first, then remaining NUMA nodes
    std::vector<uint32_t> expert_counts;  // from STRATA_NUMA_EXPERTS (empty = bind whole tier to target_node)
};

inline int detect_cuda_gpu_numa_node(int dev = 0) noexcept {
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, (int)sizeof(bus_id), dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return strata::kernels::cpu::kNoNumaNode;
    }
    return strata::kernels::cpu::gpu_numa_node_for_bus(std::string(bus_id));
#else
    (void)dev;
    return strata::kernels::cpu::kNoNumaNode;
#endif
}

inline NumaConfig resolve_numa_config(int dev = 0, int cli_numa_node = strata::kernels::cpu::kNoNumaNode) {
    namespace cpu = strata::kernels::cpu;
    NumaConfig cfg;
    const cpu::NumaTopology topo = cpu::host_numa_topology();
    if (!topo.multi_node()) return cfg;

    cfg.gpu_node = detect_cuda_gpu_numa_node(dev);
    int explicit_node = cli_numa_node >= 0 ? cli_numa_node : cpu::parse_numa_node("NCX_NUMA_NODE");
    if (explicit_node >= 0 && topo.find(explicit_node) != nullptr) {
        cfg.target_node = explicit_node;
    } else if (cfg.gpu_node >= 0 && topo.find(cfg.gpu_node) != nullptr) {
        cfg.target_node = cfg.gpu_node;
    } else {
        cfg.target_node = topo.nodes.front().node_id;
    }

    cfg.node_order.push_back(cfg.target_node);
    for (const auto& n : topo.nodes) {
        if (n.node_id != cfg.target_node) cfg.node_order.push_back(n.node_id);
    }

    cfg.expert_counts = cpu::parse_numa_expert_counts(nullptr);  // reads STRATA_NUMA_EXPERTS
    cfg.enabled = true;
    return cfg;
}

inline void bind_ram_tier(void* base, size_t bytes, const std::vector<uint64_t>& slab_sizes,
                          const NumaConfig& cfg, const char* label) noexcept {
    namespace cpu = strata::kernels::cpu;
    if (!cfg.enabled || !base || bytes == 0) return;

    if (!cfg.expert_counts.empty() && !slab_sizes.empty() && cfg.node_order.size() >= 2) {
        auto shards = cpu::plan_expert_count_shards(slab_sizes, cfg.node_order, cfg.expert_counts);
        if (!shards.empty()) {
            const bool ok = cpu::bind_pinned_shards(base, bytes, shards, /*move_pages=*/true);
            std::vector<std::pair<int, int>> fl;
            const bool verified = ok && cpu::verify_numa_shards(base, bytes, shards, &fl);
            std::fprintf(stderr, "[ncx] NUMA %s: sharded across %zu nodes via STRATA_NUMA_EXPERTS (mbind=%s, verified=%s)\n",
                         label, shards.size(), ok ? "ok" : "fallback", verified ? "yes" : "no");
            return;
        }
    }

    if (cfg.target_node >= 0) {
        const bool ok = cpu::bind_memory_nodes(base, bytes, {cfg.target_node}, /*move_pages=*/true);
        std::fprintf(stderr, "[ncx] NUMA %s: bound %.2f GiB to node %d (gpu_node=%d, mbind=%s)\n",
                     label, bytes / 1073741824.0, cfg.target_node, cfg.gpu_node, ok ? "ok" : "fallback");
    }
}

}  // namespace ncx
