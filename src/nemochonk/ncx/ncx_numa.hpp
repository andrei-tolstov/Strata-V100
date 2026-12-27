// src/nemochonk/ncx/ncx_numa.hpp - Linux NUMA placement (Isolate / Sharded / Mirror) for ncx host expert RAM tiers.
//
// Reuses Strata-V100's strata::kernels::cpu NUMA primitives (include/strata/kernels/cpu/numa.hpp):
//   - Automatic GPU PCI NUMA node detection (cudaDeviceGetPCIBusId -> /sys/bus/pci/devices/<bus>/numa_node)
//   - Policy selection via --numa-policy / NCX_NUMA_POLICY / STRATA_NUMA_POLICY (auto|isolate|sharded|mirror)
//   - NUMA Mirror: keeps primary pinned/pageable arena on GPU's NUMA node + read-only mmap mirrors on remote sockets,
//     binding NcxCpuExpertPool workers per socket so every socket reads local DRAM with zero QPI/UPI cross-traffic.
//   - Uneven per-node expert-count sharding via STRATA_NUMA_EXPERTS=<n0,n1,...> (GPU node first)
//   - Safe no-op on single-socket systems, Windows, or when mbind/set_mempolicy is blocked.
#pragma once

#include "ncx_cpu_expert.hpp"
#include "strata/kernels/cpu/numa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace ncx {

struct NumaConfig {
    bool enabled = false;
    int gpu_node = strata::kernels::cpu::kNoNumaNode;
    int target_node = strata::kernels::cpu::kNoNumaNode;
    strata::kernels::cpu::NumaPolicy policy = strata::kernels::cpu::NumaPolicy::Auto;
    strata::kernels::cpu::NumaTopology topo;
    std::vector<int> node_order;          // GPU node first, then remaining NUMA nodes
    std::vector<uint32_t> expert_counts;  // from STRATA_NUMA_EXPERTS (empty = use policy)
    std::vector<std::unique_ptr<strata::kernels::cpu::NumaArenaPlacement>> placements;  // owns read-only mirrors
    bool worker_layout_applied = false;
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

inline NumaConfig resolve_numa_config(int dev = 0, int cli_numa_node = strata::kernels::cpu::kNoNumaNode,
                                      const char* cli_policy = nullptr) {
    namespace cpu = strata::kernels::cpu;
    NumaConfig cfg;
    cfg.topo = cpu::host_numa_topology();
    if (!cfg.topo.multi_node()) return cfg;

    cfg.gpu_node = detect_cuda_gpu_numa_node(dev);
    int explicit_node = cli_numa_node >= 0 ? cli_numa_node : cpu::parse_numa_node("NCX_NUMA_NODE");
    if (explicit_node >= 0 && cfg.topo.find(explicit_node) != nullptr) {
        cfg.target_node = explicit_node;
    } else if (cfg.gpu_node >= 0 && cfg.topo.find(cfg.gpu_node) != nullptr) {
        cfg.target_node = cfg.gpu_node;
    } else {
        cfg.target_node = cfg.topo.nodes.front().node_id;
    }

    const char* pol_str = (cli_policy && *cli_policy) ? cli_policy : std::getenv("NCX_NUMA_POLICY");
    cfg.policy = cpu::parse_numa_policy(pol_str);  // falls back to STRATA_NUMA_POLICY when pol_str == nullptr

    cfg.node_order.push_back(cfg.target_node);
    for (const auto& n : cfg.topo.nodes) {
        if (n.node_id != cfg.target_node) cfg.node_order.push_back(n.node_id);
    }

    cfg.expert_counts = cpu::parse_numa_expert_counts(nullptr);  // reads STRATA_NUMA_EXPERTS
    cfg.enabled = true;
    return cfg;
}

// Pre-bind primary arena before pread_all so initial page faults stay on the target/sharded nodes.
inline void prebind_ram_tier(void* base, size_t bytes, const std::vector<uint64_t>& slab_sizes,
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
        (void)cpu::bind_memory_nodes(base, bytes, {cfg.target_node}, /*move_pages=*/true);
    }
}

// Finalize NUMA placement AFTER pread_all has populated [base, base + bytes).
// In Mirror mode (explicit or auto when RAM headroom >= 2.2x), creates read-only local DRAM mirrors on remote sockets
// and registers them + per-socket worker affinity on `cpool`.
inline void finalize_ram_tier(void* base, size_t bytes, const std::vector<uint64_t>& slab_sizes,
                              NumaConfig& cfg, int cpu_threads, const char* label,
                              NcxCpuExpertPool* cpool) {
    namespace cpu = strata::kernels::cpu;
    if (!cfg.enabled || !base || bytes == 0) return;
    if (!cfg.expert_counts.empty()) return;  // already sharded in prebind_ram_tier

    const uint32_t req_thr = (uint32_t)std::max(1, cpu_threads);
    const cpu::HostNumaPlan plan = cpu::plan_host_numa(cfg.topo, cfg.target_node, (uint64_t)bytes, req_thr, cfg.policy);
    const bool want_mirrors = (plan.mode == cpu::HostNumaMode::Mirror) && (cpool != nullptr);

    auto placement = cpu::place_expert_arena_numa(base, bytes, plan, /*create_mirrors=*/want_mirrors, /*prebound=*/false);
    if (!placement) return;

    if (placement->plan.mode == cpu::HostNumaMode::Mirror && !placement->mirrors.empty() && cpool != nullptr) {
        for (const auto& m : placement->mirrors) {
            cpool->add_numa_mirror(placement->base, placement->bytes, m.node_id, m.ptr);
        }
        if (!cfg.worker_layout_applied) {
            std::vector<int> wcpus, wnodes;
            for (const auto& np : placement->plan.node_plans) {
                for (int cpu_id : np.worker_cpus) {
                    wcpus.push_back(cpu_id);
                    wnodes.push_back(np.node_id);
                }
            }
            if (!wcpus.empty()) {
                cpool->set_numa_worker_layout(wcpus, wnodes);
                cfg.worker_layout_applied = true;
            }
        }
        std::fprintf(stderr, "[ncx] NUMA %s: mode=mirror primary=node%d mirrors=%zu (%.2f GiB/node, mbind=%s)\n",
                     label, placement->plan.primary_node, placement->mirrors.size(),
                     bytes / 1073741824.0, placement->mbind_ok ? "ok" : "fallback");
    } else {
        std::fprintf(stderr, "[ncx] NUMA %s: mode=%s primary=node%d (%.2f GiB, mbind=%s)\n",
                     label, cpu::numa_mode_name(placement->plan.mode), placement->plan.primary_node,
                     bytes / 1073741824.0, placement->mbind_ok ? "ok" : "fallback");
    }
    cfg.placements.push_back(std::move(placement));
}

}  // namespace ncx
