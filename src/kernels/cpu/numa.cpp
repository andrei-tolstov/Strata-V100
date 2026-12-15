// src/kernels/cpu/numa.cpp - Dual-socket Linux NUMA topology, placement policies, and shard/mirror ownership.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#include "strata/kernels/cpu/numa.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::kernels::cpu {
namespace {

std::vector<int> parse_cpu_range_list(const std::string& text) {
    std::vector<int> result;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto first = item.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        const auto last = item.find_last_not_of(" \t\r\n");
        const std::string token = item.substr(first, last - first + 1);
        const auto dash = token.find('-');
        if (dash == std::string::npos) {
            char* end = nullptr;
            const long v = std::strtol(token.c_str(), &end, 10);
            if (end != token.c_str() && *end == '\0' && v >= 0 && v < 65536) result.push_back((int) v);
            continue;
        }
        const std::string lo_s = token.substr(0, dash);
        const std::string hi_s = token.substr(dash + 1);
        char* end_a = nullptr;
        char* end_b = nullptr;
        const long lo = std::strtol(lo_s.c_str(), &end_a, 10);
        const long hi = std::strtol(hi_s.c_str(), &end_b, 10);
        if (end_a != lo_s.c_str() && *end_a == '\0' && end_b != hi_s.c_str() && *end_b == '\0' &&
            lo >= 0 && lo <= hi && hi < 65536) {
            for (long c = lo; c <= hi; ++c) result.push_back((int) c);
        }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

bool read_first_int(const std::filesystem::path& path, int& out) {
    std::ifstream f(path);
    if (!f) return false;
    return static_cast<bool>(f >> out);
}

bool cpu_online_in_sysfs(const std::filesystem::path& cpu_root, int cpu_id) {
    int online = 1;
    if (read_first_int(cpu_root / ("cpu" + std::to_string(cpu_id)) / "online", online)) return online != 0;
    return true;
}

void parse_node_meminfo(const std::filesystem::path& meminfo_path, uint64_t& total_bytes, uint64_t& free_bytes) {
    std::ifstream f(meminfo_path);
    if (!f) return;
    uint64_t mem_free = 0, active_file = 0, inactive_file = 0, file_pages = 0, sreclaimable = 0, shmem = 0;
    bool has_active_inactive = false;
    std::string line;
    while (std::getline(f, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string_view key = std::string_view(line).substr(0, colon);
        while (!key.empty() && (key.front() == ' ' || key.front() == '\t')) key.remove_prefix(1);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.remove_suffix(1);
        if (key.rfind("Node ", 0) == 0) {
            const auto last_sp = key.rfind(' ');
            if (last_sp != std::string_view::npos) key.remove_prefix(last_sp + 1);
        }
        uint64_t kb = 0;
        {
            std::istringstream val(line.substr(colon + 1));
            if (!(val >> kb)) continue;
        }
        const uint64_t bytes = kb * 1024ULL;
        if (key == "MemTotal") total_bytes = bytes;
        else if (key == "MemFree") mem_free = bytes;
        else if (key == "Active(file)") { active_file = bytes; has_active_inactive = true; }
        else if (key == "Inactive(file)") { inactive_file = bytes; has_active_inactive = true; }
        else if (key == "FilePages") file_pages = bytes;
        else if (key == "SReclaimable") sreclaimable = bytes;
        else if (key == "Shmem") shmem = bytes;
    }
    uint64_t reclaimable = has_active_inactive ? (active_file + inactive_file) : file_pages;
    if (reclaimable > shmem) reclaimable -= shmem;
    else reclaimable = 0;
    uint64_t avail = mem_free + reclaimable + sreclaimable;
    if (total_bytes > 0) avail = std::min(avail, total_bytes);
    free_bytes = avail;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

#ifdef __linux__
std::vector<int> current_allowed_cpus(uint32_t& quota_cpus_out) {
    std::vector<int> cpus;
    for (int count = CPU_SETSIZE;;) {
        const size_t bytes = CPU_ALLOC_SIZE(count);
        cpu_set_t* set = CPU_ALLOC(count);
        if (!set) break;
        CPU_ZERO_S(bytes, set);
        if (sched_getaffinity(0, bytes, set) == 0) {
            for (int c = 0; c < count; ++c)
                if (CPU_ISSET_S(c, bytes, set)) cpus.push_back(c);
            CPU_FREE(set);
            break;
        }
        const int err = errno;
        CPU_FREE(set);
        if (err != EINVAL || count > INT_MAX / 2) break;
        count *= 2;
    }
    double quota = -1.0, period = 0.0;
    if (std::ifstream v2("/sys/fs/cgroup/cpu.max"); v2) {
        std::string limit;
        if (v2 >> limit >> period && limit != "max") quota = std::strtod(limit.c_str(), nullptr);
    } else if (std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
               p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
               q && p) {
        if (!(q >> quota && p >> period)) quota = -1.0;
    }
    quota_cpus_out = (quota > 0.0 && period > 0.0) ? std::max(1U, (unsigned) (quota / period)) : 0U;
    return cpus;
}

bool build_nodemask(const std::vector<int>& nodes, std::vector<unsigned long>& mask, unsigned long& maxnode_out) {
    if (nodes.empty()) return false;
    int max_id = 0;
    for (int n : nodes) {
        if (n < 0 || n >= 1024) return false;
        max_id = std::max(max_id, n);
    }
    constexpr size_t kWordBits = sizeof(unsigned long) * 8;
    const size_t words = ((size_t) max_id + kWordBits) / kWordBits;
    mask.assign(std::max<size_t>(1, words), 0UL);
    for (int n : nodes) mask[(size_t) n / kWordBits] |= (1UL << ((size_t) n % kWordBits));
    // Linux mbind(2)/set_mempolicy(2) kernel contract: get_nodes() reads (maxnode - 1) bits,
    // so encoding node ID `max_id` requires maxnode >= max_id + 2 (maxnode == 1 means 0 bits -> EINVAL on node 0).
    maxnode_out = (unsigned long) (max_id + 2);
    return true;
}

// Computes floor((a * b) / c) in exact 64-bit arithmetic without __uint128_t.
// Requires c <= (1ULL << 63) and floor((a * b) / c) <= UINT64_MAX (holds for NUMA shard weights).
uint64_t mul_div_u64(uint64_t a, uint64_t b, uint64_t c) noexcept {
    if (c == 0 || a == 0 || b == 0) return 0;
    const uint64_t q = a / c, r = a % c;
    if (r <= UINT64_MAX / b) return q * b + (r * b) / c;
    const uint64_t a0 = (uint32_t) r, a1 = r >> 32;
    const uint64_t b0 = (uint32_t) b, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (uint32_t) p01 + (uint32_t) p10;
    const uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t rem = hi % c, res = 0;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t msb = rem >> 63;
        rem = (rem << 1) | ((lo >> bit) & 1ULL);
        res <<= 1;
        if (msb || rem >= c) {
            rem -= c;
            res |= 1ULL;
        }
    }
    return q * b + res;
}

bool capture_thread_mempolicy(int& mode_out, std::vector<unsigned long>& mask_out) noexcept {
#if defined(__NR_get_mempolicy)
    constexpr size_t kWordBits = sizeof(unsigned long) * 8;
    mask_out.assign((1024 + kWordBits - 1) / kWordBits, 0UL);
    int mode = 0;
    if (syscall(__NR_get_mempolicy, &mode, mask_out.data(), 1024UL + 1UL, nullptr, 0UL) != 0) return false;
    mode_out = mode;
    return true;
#else
    (void) mode_out;
    (void) mask_out;
    return false;
#endif
}

void restore_thread_mempolicy(int mode, const std::vector<unsigned long>& mask) noexcept {
#if defined(__NR_set_mempolicy)
    if (mode == MPOL_DEFAULT || mode < 0) {
        (void) syscall(__NR_set_mempolicy, MPOL_DEFAULT, nullptr, 0UL);
        return;
    }
    (void) syscall(__NR_set_mempolicy, mode, mask.data(), 1024UL + 1UL);
#else
    (void) mode;
    (void) mask;
#endif
}
#endif

}  // namespace

int NumaTopology::index_of(int node_id) const noexcept {
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].node_id == node_id) return (int) i;
    }
    return kNoNumaNode;
}

const NumaNodeInfo* NumaTopology::find(int node_id) const noexcept {
    const int idx = index_of(node_id);
    return idx >= 0 ? &nodes[(size_t) idx] : nullptr;
}

int NumaTopology::node_for_cpu(int cpu_id) const noexcept {
    for (const auto& n : nodes) {
        if (std::binary_search(n.logical_cpus.begin(), n.logical_cpus.end(), cpu_id)) return n.node_id;
    }
    return kNoNumaNode;
}

int HostNumaPlan::node_of_offset(size_t offset) const noexcept {
    for (const auto& s : pinned_shards) {
        if (offset >= s.offset && offset < s.offset + s.bytes) return s.numa_node;
    }
    return primary_node;
}

NumaPolicy parse_numa_policy(const char* value) noexcept {
    const char* raw = value != nullptr ? value : std::getenv("STRATA_NUMA_POLICY");
    if (raw == nullptr || raw[0] == '\0') return NumaPolicy::Auto;
    const std::string low = to_lower_ascii(raw);
    if (low == "isolate") return NumaPolicy::Isolate;
    if (low == "sharded") return NumaPolicy::Sharded;
    if (low == "mirror") return NumaPolicy::Mirror;
    return NumaPolicy::Auto;
}

std::vector<uint32_t> parse_numa_expert_counts(const char* value) noexcept {
    std::vector<uint32_t> out;
    const char* raw = value != nullptr ? value : std::getenv("STRATA_NUMA_EXPERTS");
    if (raw == nullptr || raw[0] == '\0') return out;
    std::string text(raw);
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t start = text.find_first_not_of(" ,\t\r\n", pos);
        if (start == std::string::npos) break;
        const size_t end = text.find_first_of(" ,\t\r\n", start);
        const std::string token = text.substr(start, (end == std::string::npos ? text.size() : end) - start);
        if (token.empty() || !std::isdigit((unsigned char) token[0])) return std::vector<uint32_t>{};
        errno = 0;
        char* stop = nullptr;
        const unsigned long long v = std::strtoull(token.c_str(), &stop, 10);
        if (errno == ERANGE || stop == token.c_str() || *stop != '\0' || v > UINT32_MAX) return std::vector<uint32_t>{};
        out.push_back((uint32_t) v);
        if (end == std::string::npos) break;
        pos = end + 1;
    }
    return out;
}

int parse_numa_node(const char* env_name, const char* value) noexcept {
    const char* raw = value != nullptr ? value : (env_name != nullptr ? std::getenv(env_name) : nullptr);
    if (raw == nullptr || raw[0] == '\0') return kNoNumaNode;
    std::string text(raw);
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return kNoNumaNode;
    const size_t last = text.find_last_not_of(" \t\r\n");
    const std::string token = text.substr(first, last - first + 1);
    const std::string low = to_lower_ascii(token);
    if (low == "auto" || low == "off" || low == "none" || low == "-1") return kNoNumaNode;
    if (!std::isdigit((unsigned char) token[0])) return kNoNumaNode;
    errno = 0;
    char* stop = nullptr;
    const unsigned long long v = std::strtoull(token.c_str(), &stop, 10);
    if (errno == ERANGE || stop == token.c_str() || *stop != '\0' || v >= 1024ULL) return kNoNumaNode;
    return (int) v;
}

std::vector<HostNumaShard> plan_expert_count_shards(const std::vector<uint64_t>& blob_sizes,
                                                    const std::vector<int>& nodes,
                                                    const std::vector<uint32_t>& counts,
                                                    uint64_t page_size) {
    std::vector<HostNumaShard> shards;
    (void) page_size;   // the shards keep the blobs' natural boundaries; mbind rounds to pages itself
    if (blob_sizes.empty() || nodes.empty() || counts.empty()) return shards;

    // The LAST node listed takes every remaining expert: counts may be shorter than the node list.
    // Byte pass: counts[i] is the NUMBER of experts placed on nodes[i], in slot order.  Walk the blobs, giving
    // each to the current node's remaining quota; when a node's quota runs out move to the next count entry.
    // Once every entry is used up the remainder goes to the LAST listed node, whatever the counts list's length.
    shards.clear();
    size_t entry = 0;
    uint64_t remaining = entry < counts.size() ? (uint64_t) counts[entry] : 0;
    uint64_t offset = 0;
    for (size_t i = 0; i < blob_sizes.size(); ++i) {
        // Move to the next entry whenever the current one is exhausted (a zero-sized blob still consumes quota).
        while (remaining == 0 && entry + 1 < counts.size()) {
            ++entry;
            remaining = (uint64_t) counts[entry];
        }
        const bool all_used = entry + 1 >= counts.size() && remaining == 0;
        const int node = all_used ? nodes.back()
                                  : (entry < nodes.size() ? nodes[entry] : nodes.back());
        if (remaining > 0) --remaining;
        if (blob_sizes[i] == 0) continue;
        if (shards.empty() || shards.back().numa_node != node) {
            shards.push_back(HostNumaShard{offset, blob_sizes[i], node});
        } else {
            shards.back().bytes += blob_sizes[i];
        }
        offset += blob_sizes[i];
    }
    shards.erase(std::remove_if(shards.begin(), shards.end(),
                                [](const HostNumaShard& s) { return s.bytes == 0; }),
                 shards.end());
    return shards;
}

bool numa_blocks_gpu(const NumaArenaPlacement* np, const void* blob_ptr) noexcept {
    if (np == nullptr || blob_ptr == nullptr) return false;
    if (!np->plan.expert_counts || np->plan.mode != HostNumaMode::Sharded || !np->mbind_ok) return false;
    return np->node_of_addr(blob_ptr) != np->plan.primary_node;
}

const char* numa_mode_name(HostNumaMode mode) noexcept {
    switch (mode) {
        case HostNumaMode::Isolate: return "isolate";
        case HostNumaMode::Sharded: return "sharded";
        case HostNumaMode::Mirror: return "mirror";
    }
    return "isolate";
}

NumaTopology parse_numa_sysfs(const std::string& sys_base,
                              const std::vector<int>& allowed_cpus,
                              uint32_t max_usable_cpus) {
    NumaTopology topo;
    const std::filesystem::path base(sys_base);
    const std::filesystem::path node_root = base / "devices/system/node";
    const std::filesystem::path cpu_root = base / "devices/system/cpu";

    std::error_code ec;
    if (!std::filesystem::exists(node_root, ec)) return topo;

    std::set<int> allowed_set(allowed_cpus.begin(), allowed_cpus.end());
    std::set<int> online_nodes;
    bool have_online = false;
    if (std::ifstream f(node_root / "online"); f) {
        std::string line;
        if (std::getline(f, line)) {
            const auto parsed = parse_cpu_range_list(line);
            online_nodes.insert(parsed.begin(), parsed.end());
            have_online = !parsed.empty();
        }
    }

    std::vector<int> candidate_nodes;
    for (const auto& entry : std::filesystem::directory_iterator(node_root, ec)) {
        if (!entry.is_directory(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("node", 0) != 0 || name.size() <= 4) continue;
        char* end = nullptr;
        const long id = std::strtol(name.c_str() + 4, &end, 10);
        if (end == name.c_str() + 4 || *end != '\0' || id < 0 || id >= 1024) continue;
        if (have_online && online_nodes.find((int) id) == online_nodes.end()) continue;
        candidate_nodes.push_back((int) id);
    }
    std::sort(candidate_nodes.begin(), candidate_nodes.end());

    for (int id : candidate_nodes) {
        const std::filesystem::path dir = node_root / ("node" + std::to_string(id));
        NumaNodeInfo info;
        info.node_id = id;
        parse_node_meminfo(dir / "meminfo", info.total_bytes, info.free_bytes);

        std::string cpulist;
        if (std::ifstream f(dir / "cpulist"); f) std::getline(f, cpulist);
        std::vector<int> node_cpus = parse_cpu_range_list(cpulist);
        std::vector<std::pair<int, int>> seen_cores;

        for (int cpu : node_cpus) {
            if (!allowed_set.empty() && allowed_set.find(cpu) == allowed_set.end()) continue;
            if (!cpu_online_in_sysfs(cpu_root, cpu)) continue;
            info.logical_cpus.push_back(cpu);
            int pkg = id, core = cpu;
            const std::filesystem::path topo_dir = cpu_root / ("cpu" + std::to_string(cpu)) / "topology";
            (void) read_first_int(topo_dir / "physical_package_id", pkg);
            (void) read_first_int(topo_dir / "core_id", core);
            const std::pair<int, int> key{pkg, core};
            if (std::find(seen_cores.begin(), seen_cores.end(), key) == seen_cores.end()) {
                seen_cores.push_back(key);
                info.physical_cpus.push_back(cpu);
            }
        }
        topo.nodes.push_back(std::move(info));
    }

    if (max_usable_cpus > 0 && !topo.nodes.empty()) {
        // Apply cgroup CPU quota evenly across nodes, preferring physical cores first.
        uint32_t total_log = 0;
        for (const auto& n : topo.nodes) total_log += (uint32_t) n.logical_cpus.size();
        if (max_usable_cpus < total_log) {
            std::vector<std::vector<int>> kept(topo.nodes.size());
            std::vector<size_t> phys_idx(topo.nodes.size(), 0);
            std::vector<size_t> smt_idx(topo.nodes.size(), 0);
            uint32_t remaining = max_usable_cpus;
            bool progress = true;
            while (remaining > 0 && progress) {
                progress = false;
                for (size_t i = 0; i < topo.nodes.size() && remaining > 0; ++i) {
                    if (phys_idx[i] < topo.nodes[i].physical_cpus.size()) {
                        kept[i].push_back(topo.nodes[i].physical_cpus[phys_idx[i]++]);
                        --remaining;
                        progress = true;
                    }
                }
            }
            progress = true;
            while (remaining > 0 && progress) {
                progress = false;
                for (size_t i = 0; i < topo.nodes.size() && remaining > 0; ++i) {
                    const auto& n = topo.nodes[i];
                    while (smt_idx[i] < n.logical_cpus.size()) {
                        const int c = n.logical_cpus[smt_idx[i]++];
                        if (std::find(kept[i].begin(), kept[i].end(), c) == kept[i].end()) {
                            kept[i].push_back(c);
                            --remaining;
                            progress = true;
                            break;
                        }
                    }
                }
            }
            for (size_t i = 0; i < topo.nodes.size(); ++i) {
                auto& n = topo.nodes[i];
                std::sort(kept[i].begin(), kept[i].end());
                n.logical_cpus = std::move(kept[i]);
                std::vector<int> filtered_phys;
                for (int c : n.physical_cpus) {
                    if (std::binary_search(n.logical_cpus.begin(), n.logical_cpus.end(), c))
                        filtered_phys.push_back(c);
                }
                n.physical_cpus = std::move(filtered_phys);
            }
        }
    }
    return topo;
}

NumaTopology host_numa_topology() {
#ifdef __linux__
    uint32_t quota = 0;
    const std::vector<int> allowed = current_allowed_cpus(quota);
    NumaTopology topo = parse_numa_sysfs("/sys", allowed, quota);
    if (!topo.nodes.empty()) return topo;
#endif
    NumaTopology fallback;
    NumaNodeInfo n0;
    n0.node_id = 0;
    const unsigned hw = std::thread::hardware_concurrency();
    for (unsigned i = 0; i < hw; ++i) n0.logical_cpus.push_back((int) i);
    n0.physical_cpus = n0.logical_cpus;
    fallback.nodes.push_back(std::move(n0));
    return fallback;
}

int parse_pci_device_numa_node(const std::string& sys_base, const std::string& pci_bus_id) {
    if (pci_bus_id.empty()) return kNoNumaNode;
    const std::filesystem::path dev_dir = std::filesystem::path(sys_base) / "bus/pci/devices";
    const std::string low = to_lower_ascii(pci_bus_id);
    int node = kNoNumaNode;
    if (read_first_int(dev_dir / pci_bus_id / "numa_node", node)) return node >= 0 ? node : kNoNumaNode;
    if (low != pci_bus_id && read_first_int(dev_dir / low / "numa_node", node)) return node >= 0 ? node : kNoNumaNode;
    return kNoNumaNode;
}

int gpu_numa_node_for_bus(const std::string& pci_bus_id) {
#ifdef __linux__
    return parse_pci_device_numa_node("/sys", pci_bus_id);
#else
    (void) pci_bus_id;
    return kNoNumaNode;
#endif
}

HostNumaPlan plan_host_numa(const NumaTopology& topo, int gpu_node, uint64_t pinned_bytes,
                            uint32_t requested_threads, NumaPolicy policy, uint64_t page_size) {
    HostNumaPlan plan;
    if (topo.nodes.empty()) return plan;

    uint64_t native_page = 4096ULL;
#ifdef __linux__
    const long native = sysconf(_SC_PAGESIZE);
    if (native > 0) native_page = (uint64_t) native;
#endif
    if (page_size == 0) page_size = native_page;
    else if ((page_size & (page_size - 1ULL)) != 0ULL || page_size < native_page) {
        throw std::invalid_argument("plan_host_numa: page_size must be a power of two >= native page size");
    }

    const NumaNodeInfo* gpu_info = (gpu_node >= 0) ? topo.find(gpu_node) : nullptr;
    if (!gpu_info) gpu_info = &topo.nodes.front();
    plan.primary_node = gpu_info->node_id;

    const auto headroom_for = [](const NumaNodeInfo& n) -> uint64_t {
        return n.total_bytes > 0 ? std::min<uint64_t>(2ULL << 30, n.total_bytes / 16ULL) : 0ULL;
    };
    const auto usable_free_for = [&](const NumaNodeInfo& n) -> uint64_t {
        const uint64_t h = headroom_for(n);
        return n.free_bytes > h ? (n.free_bytes - h) : 0ULL;
    };

    HostNumaMode mode = HostNumaMode::Isolate;
    if (topo.multi_node()) {
        if (policy == NumaPolicy::Isolate) mode = HostNumaMode::Isolate;
        else if (policy == NumaPolicy::Sharded) mode = HostNumaMode::Sharded;
        else if (policy == NumaPolicy::Mirror) mode = HostNumaMode::Mirror;
        else if (pinned_bytes == 0) mode = HostNumaMode::Sharded;
        else {
            const uint64_t headroom = headroom_for(*gpu_info);
            const bool ram_known = gpu_info->total_bytes > 0;
            const bool ram_fits = !ram_known || gpu_info->free_bytes >= pinned_bytes + headroom;
            const size_t local_phys =
                gpu_info->physical_cpus.empty() ? gpu_info->logical_cpus.size() : gpu_info->physical_cpus.size();
            const bool threads_fit = requested_threads == 0 || requested_threads <= local_phys;
            if (ram_fits && threads_fit) {
                mode = HostNumaMode::Isolate;
            } else if (ram_fits) {
                uint64_t total_free = 0;
                bool every_node_fits = true;
                const uint64_t per_node_need = pinned_bytes + std::min<uint64_t>(1ULL << 30, pinned_bytes / 4);
                for (const auto& n : topo.nodes) {
                    total_free += n.free_bytes;
                    if (n.total_bytes > 0 && n.free_bytes < per_node_need) every_node_fits = false;
                }
                const uint64_t mirror_threshold = (uint64_t) (2.2 * (double) pinned_bytes);
                mode = (every_node_fits && total_free >= mirror_threshold) ? HostNumaMode::Mirror : HostNumaMode::Sharded;
            } else {
                mode = HostNumaMode::Sharded;
            }
        }
    }
    plan.mode = mode;

    const auto node_phys = [](const NumaNodeInfo& n) -> const std::vector<int>& {
        return !n.physical_cpus.empty() ? n.physical_cpus : n.logical_cpus;
    };
    const auto node_ordered_cpus = [&](const NumaNodeInfo& n) -> std::vector<int> {
        std::vector<int> out = node_phys(n);
        for (int c : n.logical_cpus) {
            if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
        }
        return out;
    };

    constexpr uint32_t kMaxSocketAutoWorkers = 16U;
    constexpr uint32_t kMaxTotalAutoWorkers = 32U;

    if (mode == HostNumaMode::Isolate || !topo.multi_node()) {
        const auto& phys = node_phys(*gpu_info);
        const auto cpus = node_ordered_cpus(*gpu_info);
        uint32_t workers = 0;
        if (!cpus.empty()) {
            if (requested_threads > 0) {
                workers = std::min<uint32_t>(requested_threads, (uint32_t) cpus.size());
            } else {
                const uint32_t cnt = (uint32_t) phys.size();
                workers = std::min(kMaxSocketAutoWorkers, cnt > 2 ? cnt - 2U : std::max(1U, cnt));
            }
        }
        HostNumaNodePlan np;
        np.node_id = gpu_info->node_id;
        np.worker_threads = workers;
        if (!cpus.empty() && workers > 0) {
            const uint32_t bg = workers > 1 ? workers - 1U : 0U;
            for (uint32_t i = 0; i < bg; ++i) np.worker_cpus.push_back(cpus[i]);
            plan.service_cpu = cpus[bg];
        }
        plan.node_plans.push_back(std::move(np));
        if (pinned_bytes > 0) {
            plan.pinned_shards.push_back(HostNumaShard{0, (size_t) pinned_bytes, plan.primary_node});
        }
        return plan;
    }

    // Multi-socket Sharded or Mirror: primary GPU node first.
    std::vector<const NumaNodeInfo*> ordered;
    ordered.push_back(gpu_info);
    for (const auto& n : topo.nodes) {
        if (n.node_id != gpu_info->node_id) ordered.push_back(&n);
    }

    if (requested_threads == 0) {
        uint32_t budget = kMaxTotalAutoWorkers;
        for (size_t idx = 0; idx < ordered.size(); ++idx) {
            const auto& n = *ordered[idx];
            const auto& cpus = node_phys(n);
            const uint32_t phys = (uint32_t) cpus.size();
            uint32_t w = 0;
            HostNumaNodePlan np;
            np.node_id = n.node_id;
            if (phys > 0 && budget > 0) {
                if (idx == 0) {
                    w = std::min({kMaxSocketAutoWorkers, budget, phys > 2 ? phys - 2U : std::max(1U, phys)});
                    const uint32_t bg = w > 1 ? w - 1U : 0U;
                    plan.service_cpu = cpus[std::min<size_t>(bg, cpus.size() - 1U)];
                    for (uint32_t j = 0; j < bg && j < cpus.size(); ++j) np.worker_cpus.push_back(cpus[j]);
                } else {
                    w = std::min({kMaxSocketAutoWorkers, budget, phys > 1 ? phys - 1U : std::max(1U, phys)});
                    for (uint32_t j = 0; j < w && j < cpus.size(); ++j) np.worker_cpus.push_back(cpus[j]);
                }
            }
            np.worker_threads = w;
            budget -= w;
            plan.node_plans.push_back(std::move(np));
        }
    } else {
        std::vector<std::vector<int>> ocpus(ordered.size());
        size_t total_cap = 0;
        for (size_t i = 0; i < ordered.size(); ++i) {
            ocpus[i] = node_ordered_cpus(*ordered[i]);
            total_cap += ocpus[i].size();
        }
        uint32_t target = std::min<uint32_t>(requested_threads, (uint32_t) total_cap);
        std::vector<uint32_t> counts(ordered.size(), 0);
        size_t rr = 0;
        while (target > 0) {
            bool placed = false;
            for (size_t step = 0; step < ordered.size(); ++step) {
                const size_t idx = (rr + step) % ordered.size();
                if (counts[idx] < ocpus[idx].size()) {
                    ++counts[idx];
                    --target;
                    rr = (idx + 1) % ordered.size();
                    placed = true;
                    break;
                }
            }
            if (!placed) break;
        }
        for (size_t idx = 0; idx < ordered.size(); ++idx) {
            HostNumaNodePlan np;
            np.node_id = ordered[idx]->node_id;
            np.worker_threads = counts[idx];
            if (idx == 0 && counts[idx] > 0) {
                const uint32_t bg = counts[idx] - 1U;
                plan.service_cpu = ocpus[idx][bg];
                for (uint32_t j = 0; j < bg; ++j) np.worker_cpus.push_back(ocpus[idx][j]);
            } else {
                for (uint32_t j = 0; j < counts[idx]; ++j) np.worker_cpus.push_back(ocpus[idx][j]);
            }
            plan.node_plans.push_back(std::move(np));
        }
    }

    if (pinned_bytes == 0) return plan;

    if (mode == HostNumaMode::Mirror) {
        plan.pinned_shards.push_back(HostNumaShard{0, (size_t) pinned_bytes, plan.primary_node});
        return plan;
    }

    // Sharded mode: distribute proportionally to usable free memory (or evenly when meminfo unknown), page-aligned.
    std::vector<uint64_t> weights(ordered.size(), 1ULL);
    uint64_t sum_w = 0;
    bool all_known = true;
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (ordered[i]->total_bytes == 0) { all_known = false; break; }
        weights[i] = std::max<uint64_t>(1ULL, usable_free_for(*ordered[i]));
        sum_w += weights[i];
    }
    if (!all_known || sum_w == 0) {
        weights.assign(ordered.size(), 1ULL);
        sum_w = (uint64_t) ordered.size();
    }

    size_t offset = 0;
    for (size_t i = 0; i < ordered.size(); ++i) {
        size_t len = 0;
        if (i + 1 == ordered.size()) {
            len = (size_t) pinned_bytes - offset;
        } else {
            const uint64_t raw = mul_div_u64(pinned_bytes, weights[i], sum_w);
            len = (size_t) ((raw / page_size) * page_size);
            if (offset + len > (size_t) pinned_bytes) len = (size_t) pinned_bytes - offset;
        }
        if (len > 0) {
            plan.pinned_shards.push_back(HostNumaShard{offset, len, ordered[i]->node_id});
            offset += len;
        }
    }
    return plan;
}

static bool mbind_page_range(uintptr_t start, uintptr_t end, const std::vector<int>& nodes, bool move_pages) noexcept {
#if defined(__linux__) && defined(__NR_mbind)
    if (end <= start || nodes.empty()) return false;
    std::vector<unsigned long> mask;
    unsigned long maxnode = 0;
    if (!build_nodemask(nodes, mask, maxnode)) return false;
    const unsigned flags = move_pages ? MPOL_MF_MOVE : 0U;
    if (syscall(__NR_mbind, (void*) start, (size_t) (end - start), MPOL_BIND, mask.data(), maxnode, flags) == 0) {
        return true;
    }
    // DMA-pinned (cudaHostRegister) or mlocked pages cannot be migrated by MPOL_MF_MOVE (kernel returns EIO/EBUSY/EINVAL).
    // Fall back to setting the VMA policy without migration (flags=0), but only report success when sampled resident
    // pages across the range actually reside on one of the target nodes (avoids false positives on wrong-node DMA pages).
    if (move_pages && (errno == EIO || errno == EBUSY || errno == EINVAL)) {
        if (syscall(__NR_mbind, (void*) start, (size_t) (end - start), MPOL_BIND, mask.data(), maxnode, 0U) == 0) {
            constexpr size_t kSamples = 16;
            const uintptr_t span = (end - 1) - start;
            for (size_t i = 0; i < kSamples; ++i) {
                const uintptr_t off = (kSamples > 1 && span > 0) ? (uintptr_t) (((uint64_t) span * i) / (kSamples - 1)) : 0;
                const int n = query_page_numa_node((const void*) (start + off));
                if (n >= 0 && std::find(nodes.begin(), nodes.end(), n) == nodes.end()) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
#else
    (void) start; (void) end; (void) nodes; (void) move_pages;
    return false;
#endif
}

bool bind_memory_nodes(void* addr, size_t bytes, const std::vector<int>& nodes, bool move_pages) noexcept {
#if defined(__linux__) && defined(__NR_mbind)
    if (addr == nullptr || bytes == 0 || nodes.empty()) return false;
    const long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t p_sz = ps > 0 ? (uintptr_t) ps : 4096ULL;
    const uintptr_t start = (uintptr_t) addr & ~(p_sz - 1ULL);
    const uintptr_t map_end_down = ((uintptr_t) addr + bytes) & ~(p_sz - 1ULL);
    const uintptr_t raw_end = ((uintptr_t) addr + bytes + p_sz - 1ULL) & ~(p_sz - 1ULL);
    const uintptr_t end = map_end_down >= start + p_sz ? map_end_down : raw_end;
    return mbind_page_range(start, end, nodes, move_pages);
#else
    (void) addr; (void) bytes; (void) nodes; (void) move_pages;
    return false;
#endif
}

bool bind_pinned_shards(void* base, size_t bytes, const std::vector<HostNumaShard>& shards,
                        bool move_pages) noexcept {
#if defined(__linux__) && defined(__NR_mbind)
    if (base == nullptr || bytes == 0 || shards.empty()) return false;
    const long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t p_sz = ps > 0 ? (uintptr_t) ps : 4096ULL;
    const uintptr_t map_end_down = ((uintptr_t) base + bytes) & ~(p_sz - 1ULL);
    bool all_ok = true;
    size_t bound_shards = 0;
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& s = shards[i];
        if (s.bytes == 0 || s.numa_node < 0 || s.offset >= bytes) continue;
        const size_t len = std::min(s.bytes, bytes - s.offset);
        const uintptr_t s_addr = (uintptr_t) base + s.offset;
        const uintptr_t start = s_addr & ~(p_sz - 1ULL);
        const uintptr_t raw_end = (s_addr + len + p_sz - 1ULL) & ~(p_sz - 1ULL);
        const uintptr_t bound_end = map_end_down >= start + p_sz ? map_end_down : raw_end;
        uintptr_t limit_end = bound_end;
        if (i + 1 < shards.size()) {
            const uintptr_t next_down = (s_addr + len) & ~(p_sz - 1ULL);
            if (next_down > start) limit_end = std::min(limit_end, next_down);
        }
        const uintptr_t end = std::min(raw_end, limit_end);
        if (end <= start) continue;
        ++bound_shards;
        if (!mbind_page_range(start, end, {s.numa_node}, move_pages)) all_ok = false;
    }
    return bound_shards > 0 && all_ok;
#else
    (void) base; (void) bytes; (void) shards; (void) move_pages;
    return false;
#endif
}

bool verify_numa_shards(const void* base, size_t bytes, const std::vector<HostNumaShard>& shards,
                        std::vector<std::pair<int, int>>* first_last_out) noexcept {
    if (first_last_out != nullptr) first_last_out->clear();
#if defined(__linux__) && defined(__NR_get_mempolicy)
    if (base == nullptr || bytes == 0 || shards.empty()) return false;
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t p_sz = ps > 0 ? (size_t) ps : 4096ULL;
    bool all_match = true;
    size_t checked = 0;
    for (size_t si = 0; si < shards.size(); ++si) {
        const auto& s = shards[si];
        if (s.bytes == 0 || s.numa_node < 0 || s.offset >= bytes) {
            if (first_last_out != nullptr) first_last_out->emplace_back(kNoNumaNode, kNoNumaNode);
            continue;
        }
        const size_t len = std::min(s.bytes, bytes - s.offset);
        const uintptr_t s_addr = (uintptr_t) base + s.offset;
        // Skip a trailing partial page shared with the next shard when probing the shard interior.
        uintptr_t last_addr = s_addr + len - 1;
        if (si + 1 < shards.size()) {
            const uintptr_t boundary = s_addr + len;
            const uintptr_t prev_page_end = (boundary & ~(uintptr_t) (p_sz - 1));
            if (prev_page_end > s_addr) last_addr = prev_page_end - 1;
        }
        const int first_node = query_page_numa_node((const void*) s_addr);
        const int last_node = query_page_numa_node((const void*) last_addr);
        if (first_last_out != nullptr) first_last_out->emplace_back(first_node, last_node);
        ++checked;
        constexpr size_t kSamples = 16;
        const uintptr_t span = last_addr > s_addr ? (last_addr - s_addr) : 0;
        for (size_t i = 0; i < kSamples; ++i) {
            const uintptr_t off = (kSamples > 1 && span > 0) ? (uintptr_t) (((uint64_t) span * i) / (kSamples - 1)) : 0;
            const int n = query_page_numa_node((const void*) (s_addr + off));
            if (n >= 0 && n != s.numa_node) all_match = false;
        }
    }
    return checked > 0 && all_match;
#else
    (void) base; (void) bytes; (void) shards;
    return false;
#endif
}

int query_page_numa_node(const void* addr) noexcept {
#if defined(__linux__) && defined(__NR_get_mempolicy)
    if (addr == nullptr) return kNoNumaNode;
    int node = -1;
    if (syscall(__NR_get_mempolicy, &node, nullptr, 0UL, (void*) addr, MPOL_F_NODE | MPOL_F_ADDR) == 0 && node >= 0) {
        return node;
    }
#else
    (void) addr;
#endif
    return kNoNumaNode;
}

ScopedThreadMemPolicy::ScopedThreadMemPolicy(int node_id) noexcept {
#if defined(__linux__) && defined(__NR_set_mempolicy) && defined(__NR_get_mempolicy)
    if (node_id < 0) return;
    captured_ = capture_thread_mempolicy(prev_mode_, prev_mask_);
    if (!captured_) return;
    std::vector<unsigned long> mask;
    unsigned long maxnode = 0;
    if (build_nodemask({node_id}, mask, maxnode) &&
        syscall(__NR_set_mempolicy, MPOL_BIND, mask.data(), maxnode) == 0) {
        active_ = true;
    }
#else
    (void) node_id;
#endif
}

ScopedThreadMemPolicy::~ScopedThreadMemPolicy() noexcept {
#if defined(__linux__)
    if (active_ && captured_) restore_thread_mempolicy(prev_mode_, prev_mask_);
#else
    (void) active_; (void) captured_; (void) prev_mode_; (void) prev_mask_;
#endif
}

NumaArenaPlacement::~NumaArenaPlacement() {
#ifdef __linux__
    for (const auto& m : mirrors) {
        if (m.ptr != nullptr && m.bytes > 0) munmap(m.ptr, m.bytes);
    }
#endif
}

int NumaArenaPlacement::node_of_addr(const void* ptr) const noexcept {
    if (ptr == nullptr || base == nullptr || bytes == 0) return kNoNumaNode;
    const uint8_t* p = (const uint8_t*) ptr;
    if (p < base || p >= base + bytes) return kNoNumaNode;
    return plan.node_of_offset((size_t) (p - base));
}

const uint8_t* NumaArenaPlacement::resolve_blob(const uint8_t* blob, int worker_node) const noexcept {
    if (plan.mode != HostNumaMode::Mirror || blob == nullptr || base == nullptr || bytes == 0) return blob;
    if (blob < base || blob >= base + bytes) return blob;
    for (const auto& m : mirrors) {
        if (m.node_id == worker_node && m.ptr != nullptr) return m.ptr + (blob - base);
    }
    return blob;
}

std::unique_ptr<NumaArenaPlacement> place_expert_arena_numa(void* base, size_t bytes, const HostNumaPlan& plan,
                                                            bool create_mirrors, bool prebound) {
    auto p = std::make_unique<NumaArenaPlacement>();
    p->plan = plan;
    p->base = (const uint8_t*) base;
    p->bytes = bytes;
    if (base == nullptr || bytes == 0) return p;

    if (prebound) {
        p->mbind_ok = true;
    } else if (plan.mode == HostNumaMode::Isolate || plan.mode == HostNumaMode::Mirror) {
        p->mbind_ok = bind_memory_nodes(base, bytes, {plan.primary_node}, true);
        // If mbind on the primary pinned/driver VMA was still refused, allow mirror creation when the primary arena
        // is already resident on primary_node (e.g. via MPOL_PREFERRED / local first-touch).
        if (!p->mbind_ok && plan.mode == HostNumaMode::Mirror &&
            query_page_numa_node(base) == plan.primary_node &&
            query_page_numa_node((const uint8_t*) base + (bytes - 1)) == plan.primary_node) {
            p->mbind_ok = true;
        }
    } else {
        p->mbind_ok = bind_pinned_shards(base, bytes, plan.pinned_shards, true);
    }

    if (!p->mbind_ok) {
        p->plan.mode = HostNumaMode::Isolate;
        return p;
    }

#ifdef __linux__
    if (plan.mode == HostNumaMode::Mirror && create_mirrors && plan.node_plans.size() > 1) {
        for (const auto& np : plan.node_plans) {
            if (np.node_id == plan.primary_node || np.node_id < 0) continue;
            void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED) continue;
            if (!bind_memory_nodes(m, bytes, {np.node_id}, false)) {
                munmap(m, bytes);
                continue;
            }
            std::memcpy(m, base, bytes);
            (void) mprotect(m, bytes, PROT_READ);
            p->mirrors.push_back(NumaArenaPlacement::MirrorSlice{np.node_id, (uint8_t*) m, bytes});
        }
        if (p->mirrors.empty()) p->plan.mode = HostNumaMode::Isolate;
    }
#else
    (void) create_mirrors;
    if (p->plan.mode == HostNumaMode::Mirror) p->plan.mode = HostNumaMode::Isolate;
#endif
    return p;
}

}  // namespace strata::kernels::cpu
