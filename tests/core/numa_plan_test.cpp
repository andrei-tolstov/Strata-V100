// tests/core/numa_plan_test.cpp - Unit and ExpertPool parity tests for Linux dual-socket NUMA planning and placement.
#include "strata/kernels/cpu/numa.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "numa_plan_test FAILED: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

namespace cpu = strata::kernels::cpu;

static void write_text(const std::filesystem::path& p, const std::string& content) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream f(p);
    CHECK(f.good());
    f << content;
}

static void create_synthetic_2p_sysfs(const std::filesystem::path& base) {
    write_text(base / "devices/system/node/online", "0-1\n");
    // 2 sockets, 12 physical + 12 SMT logical CPUs each (E5-2696 v2 layout).
    write_text(base / "devices/system/node/node0/cpulist", "0-11,24-35\n");
    write_text(base / "devices/system/node/node1/cpulist", "12-23,36-47\n");
    const std::string mem0 =
        "Node 0 MemTotal:       33554432 kB\n"
        "Node 0 MemFree:        32000000 kB\n"
        "Node 0 Active(file):     512000 kB\n"
        "Node 0 Inactive(file):   512000 kB\n";
    const std::string mem1 =
        "Node 1 MemTotal:       33554432 kB\n"
        "Node 1 MemFree:        32000000 kB\n"
        "Node 1 Active(file):     512000 kB\n"
        "Node 1 Inactive(file):   512000 kB\n";
    write_text(base / "devices/system/node/node0/meminfo", mem0);
    write_text(base / "devices/system/node/node1/meminfo", mem1);

    for (int p = 0; p < 12; ++p) {
        for (int c : {p, p + 24}) {
            const auto t = base / "devices/system/cpu" / ("cpu" + std::to_string(c)) / "topology";
            write_text(t / "physical_package_id", "0\n");
            write_text(t / "core_id", std::to_string(p) + "\n");
        }
        for (int c : {p + 12, p + 36}) {
            const auto t = base / "devices/system/cpu" / ("cpu" + std::to_string(c)) / "topology";
            write_text(t / "physical_package_id", "1\n");
            write_text(t / "core_id", std::to_string(p) + "\n");
        }
    }
    write_text(base / "bus/pci/devices/0000:81:00.0/numa_node", "1\n");
}

static void test_policy_parsing() {
    CHECK(cpu::parse_numa_policy("auto") == cpu::NumaPolicy::Auto);
    CHECK(cpu::parse_numa_policy("isolate") == cpu::NumaPolicy::Isolate);
    CHECK(cpu::parse_numa_policy("SHARDED") == cpu::NumaPolicy::Sharded);
    CHECK(cpu::parse_numa_policy("Mirror") == cpu::NumaPolicy::Mirror);
    CHECK(cpu::parse_numa_policy("unknown-value") == cpu::NumaPolicy::Auto);
}

static void test_synthetic_2p_planning() {
    const auto tmp = std::filesystem::temp_directory_path() / "strata_numa_plan_test_sysfs";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    create_synthetic_2p_sysfs(tmp);

    const cpu::NumaTopology topo = cpu::parse_numa_sysfs(tmp.string());
    CHECK(topo.multi_node());
    CHECK(topo.node_count() == 2);
    CHECK(topo.nodes[0].physical_cpus.size() == 12);
    CHECK(topo.nodes[0].logical_cpus.size() == 24);
    CHECK(topo.nodes[1].physical_cpus.size() == 12);
    CHECK(topo.nodes[1].logical_cpus.size() == 24);
    CHECK(topo.node_for_cpu(3) == 0);
    CHECK(topo.node_for_cpu(24) == 0);
    CHECK(topo.node_for_cpu(15) == 1);
    CHECK(topo.node_for_cpu(47) == 1);

    const int gpu_node = cpu::parse_pci_device_numa_node(tmp.string(), "0000:81:00.0");
    CHECK(gpu_node == 1);

    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    // Fits on GPU socket 1 with 8 local threads -> Auto selects Isolate.
    const cpu::HostNumaPlan p_iso = cpu::plan_host_numa(topo, gpu_node, 12ULL * kGiB, 8, cpu::NumaPolicy::Auto, 4096);
    CHECK(p_iso.mode == cpu::HostNumaMode::Isolate);
    CHECK(p_iso.primary_node == 1);
    CHECK(p_iso.node_plans.size() == 1);
    CHECK(p_iso.node_plans[0].node_id == 1);
    CHECK(p_iso.pinned_shards.size() == 1);
    CHECK(p_iso.pinned_shards[0].numa_node == 1);

    // Threads span both sockets and 12 GiB fits in mirror (>= 2.2x) -> Auto selects Mirror.
    const cpu::HostNumaPlan p_mir = cpu::plan_host_numa(topo, gpu_node, 12ULL * kGiB, 18, cpu::NumaPolicy::Auto, 4096);
    CHECK(p_mir.mode == cpu::HostNumaMode::Mirror);
    CHECK(p_mir.primary_node == 1);
    CHECK(p_mir.node_plans.size() == 2);

    // 29 GiB fits primary node (free ~31.49 GiB vs 29 + 2 GiB headroom? wait: test 31 GiB for RAM overflow -> Sharded,
    // and 29 GiB with threads=18 when total free ~63.0 GiB < 2.2 * 29 = 63.8 GiB -> Sharded).
    const cpu::HostNumaPlan p_sh = cpu::plan_host_numa(topo, gpu_node, 29ULL * kGiB, 18, cpu::NumaPolicy::Auto, 4096);
    CHECK(p_sh.mode == cpu::HostNumaMode::Sharded);
    CHECK(p_sh.primary_node == 1);
    CHECK(p_sh.node_plans.size() == 2);
    CHECK(p_sh.pinned_shards.size() == 2);
    CHECK(p_sh.pinned_shards[0].numa_node == 1);
    CHECK(p_sh.pinned_shards[1].numa_node == 0);
    CHECK(p_sh.pinned_shards[0].bytes + p_sh.pinned_shards[1].bytes == 29ULL * kGiB);

    const cpu::HostNumaPlan p_ram_sh = cpu::plan_host_numa(topo, gpu_node, 31ULL * kGiB, 8, cpu::NumaPolicy::Auto, 4096);
    CHECK(p_ram_sh.mode == cpu::HostNumaMode::Sharded);

    // Explicit overrides.
    const cpu::HostNumaPlan p_force_sh = cpu::plan_host_numa(topo, gpu_node, 4ULL * kGiB, 4, cpu::NumaPolicy::Sharded, 4096);
    CHECK(p_force_sh.mode == cpu::HostNumaMode::Sharded);
    const cpu::HostNumaPlan p_force_iso = cpu::plan_host_numa(topo, gpu_node, 4ULL * kGiB, 18, cpu::NumaPolicy::Isolate, 4096);
    CHECK(p_force_iso.mode == cpu::HostNumaMode::Isolate);

    std::filesystem::remove_all(tmp, ec);

    // Exercise 64-bit mul_div_u64 bit-loop (>64-bit intermediate product) on large memory topology.
    cpu::NumaTopology big_topo;
    big_topo.nodes.push_back(cpu::NumaNodeInfo{0, 1024ULL * kGiB, 900ULL * kGiB, {0}, {0}});
    big_topo.nodes.push_back(cpu::NumaNodeInfo{1, 1024ULL * kGiB, 600ULL * kGiB, {1}, {1}});
    const cpu::HostNumaPlan p_big = cpu::plan_host_numa(big_topo, 0, 500ULL * kGiB, 2, cpu::NumaPolicy::Sharded, 4096);
    CHECK(p_big.mode == cpu::HostNumaMode::Sharded);
    CHECK(p_big.pinned_shards.size() == 2);
    CHECK(p_big.pinned_shards[0].bytes + p_big.pinned_shards[1].bytes == 500ULL * kGiB);
    CHECK(p_big.pinned_shards[0].bytes > p_big.pinned_shards[1].bytes);

    // Failed mbind degrades Sharded/Mirror placement honestly to Isolate with 0 mirrors.
    std::vector<uint8_t> dummy_buf(8192, 0);
    cpu::HostNumaPlan invalid_plan;
    invalid_plan.mode = cpu::HostNumaMode::Sharded;
    invalid_plan.primary_node = 999;
    invalid_plan.pinned_shards = {
        cpu::HostNumaShard{0, 4096, 999},
        cpu::HostNumaShard{4096, 4096, 998},
    };
    auto placed = cpu::place_expert_arena_numa(dummy_buf.data(), dummy_buf.size(), invalid_plan, true);
    CHECK(placed != nullptr);
    CHECK(!placed->mbind_ok);
    CHECK(placed->plan.mode == cpu::HostNumaMode::Isolate);
    CHECK(placed->mirrors.empty());

    // Shards all filtered out (numa_node < 0) must never report mbind_ok = true.
    cpu::HostNumaPlan filtered_plan;
    filtered_plan.mode = cpu::HostNumaMode::Sharded;
    filtered_plan.primary_node = 0;
    filtered_plan.pinned_shards = {
        cpu::HostNumaShard{0, 4096, -1},
        cpu::HostNumaShard{4096, 4096, -1},
    };
    auto placed_filtered = cpu::place_expert_arena_numa(dummy_buf.data(), dummy_buf.size(), filtered_plan, true);
    CHECK(placed_filtered != nullptr);
    CHECK(!placed_filtered->mbind_ok);
    CHECK(placed_filtered->plan.mode == cpu::HostNumaMode::Isolate);
}

static void test_pool_numa_parity() {
    if (!cpu::cpu_avx1_ok()) {
        std::printf("numa_plan_test: pool parity skipped (no AVX1)\n");
        return;
    }
    cpu::NativeFmt f;
    std::string err;
    CHECK(cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err));

    constexpr int kNumExperts = 2;
    const size_t arena_bytes = (size_t) kNumExperts * f.bytes;
    std::vector<uint8_t> arena(arena_bytes);
    {
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (int e = 0; e < kNumExperts; ++e) {
            for (size_t i = 0; i < weights.size(); ++i)
                weights[i] = 0.02f * std::sin((float) (i + (size_t) e * 97U) * 0.17f);
            uint8_t* dst = arena.data() + (size_t) e * f.bytes;
            ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), dst, 0, cpu::FF, cpu::H, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), dst + f.up_off, 0, cpu::FF, cpu::H, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), dst + f.down_off, 0, cpu::H, cpu::FF, nullptr);
        }
    }

    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 19 * t) * 0.029f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }

    // Synthetic Sharded placement: expert 0 -> node 0, expert 1 -> node 1.
    cpu::NumaArenaPlacement sharded_np;
    sharded_np.base = arena.data();
    sharded_np.bytes = arena_bytes;
    sharded_np.plan.mode = cpu::HostNumaMode::Sharded;
    sharded_np.plan.primary_node = 0;
    sharded_np.plan.pinned_shards = {
        cpu::HostNumaShard{0, f.bytes, 0},
        cpu::HostNumaShard{f.bytes, f.bytes, 1},
    };
    CHECK(sharded_np.node_of_addr(arena.data()) == 0);
    CHECK(sharded_np.node_of_addr(arena.data() + f.bytes) == 1);
    CHECK(sharded_np.node_of_addr(arena.data() + arena_bytes) == cpu::kNoNumaNode);
    CHECK(sharded_np.resolve_blob(arena.data() + f.bytes, 0) == arena.data() + f.bytes);

    // Synthetic Mirror placement (uses mmap on Linux because ~NumaArenaPlacement unmaps mirror pointers).
    cpu::NumaArenaPlacement mirror_np;
    mirror_np.base = arena.data();
    mirror_np.bytes = arena_bytes;
    mirror_np.plan.mode = cpu::HostNumaMode::Mirror;
    mirror_np.plan.primary_node = 1;
#if defined(__linux__)
    void* m0 = mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m0 != MAP_FAILED);
    std::memcpy(m0, arena.data(), arena_bytes);
    (void) mprotect(m0, arena_bytes, PROT_READ);
    mirror_np.mirrors.push_back(cpu::NumaArenaPlacement::MirrorSlice{0, (uint8_t*) m0, arena_bytes});
    CHECK(mirror_np.resolve_blob(arena.data() + f.bytes, 0) == (const uint8_t*) m0 + f.bytes);
    CHECK(mirror_np.resolve_blob(arena.data() + f.bytes, 1) == arena.data() + f.bytes);
#endif

    std::vector<float> ref((size_t) kNumExperts * cpu::MAXT * cpu::H, 0.0f);
    std::vector<float> out((size_t) kNumExperts * cpu::MAXT * cpu::H, 0.0f);
    std::vector<cpu::ExpertJobMulti> jobs(kNumExperts);
    auto setup_jobs = [&](std::vector<float>& dst) {
        std::fill(dst.begin(), dst.end(), 0.0f);
        for (int e = 0; e < kNumExperts; ++e) {
            jobs[e].blob = arena.data() + (size_t) e * f.bytes;
            jobs[e].nt = (e == 0) ? 1 : 4;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = dst.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
    };

    cpu::ExpertPool pool(3, false);
    setup_jobs(ref);
    pool.set_numa_placement(nullptr);
    pool.run_split_multi_native(f, jobs.data(), kNumExperts);
    for (float v : ref) CHECK(std::isfinite(v));

    for (const cpu::NumaArenaPlacement* np : {&sharded_np, &mirror_np}) {
        setup_jobs(out);
        pool.set_numa_placement(np);
        pool.run_split_multi_native(f, jobs.data(), kNumExperts);
        CHECK(std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0);
    }
    pool.set_numa_placement(nullptr);

    // Also verify default_numa_placement() pickup on a newly constructed pool when STRATA_POOL_DEP=1.
#if !defined(_WIN32)
    setenv("STRATA_POOL_DEP", "1", 1);
#else
    _putenv_s("STRATA_POOL_DEP", "1");
#endif
    {
        cpu::ExpertPool dep_pool(3, false);
        cpu::ExpertPool::default_numa_placement().store(&sharded_np, std::memory_order_release);
        setup_jobs(out);
        dep_pool.run_split_multi_native(f, jobs.data(), kNumExperts);
        cpu::ExpertPool::default_numa_placement().store(nullptr, std::memory_order_release);
        CHECK(std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0);
    }
#if !defined(_WIN32)
    unsetenv("STRATA_POOL_DEP");
#else
    _putenv_s("STRATA_POOL_DEP", "");
#endif
}

static void test_linux_node0_mbind() {
#if defined(__linux__)
    const auto topo = cpu::host_numa_topology();
    if (topo.find(0) == nullptr) return;
    const size_t len = 65536;
    void* buf = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(buf != MAP_FAILED);
    // Regression check for Linux mbind/set_mempolicy maxnode off-by-one on node 0 (maxnode must be >= max_id + 2).
    CHECK(cpu::bind_memory_nodes(buf, len, {0}, false));
    std::memset(buf, 0x5a, len);
    CHECK(cpu::bind_memory_nodes(buf, len, {0}, true));
    CHECK(cpu::query_page_numa_node(buf) == 0);
    CHECK(cpu::query_page_numa_node((const uint8_t*) buf + len - 1) == 0);
    {
        cpu::ScopedThreadMemPolicy guard(0);
        CHECK(guard.active());
    }
    munmap(buf, len);
#endif
}

int main() {
    test_policy_parsing();
    test_synthetic_2p_planning();
    test_linux_node0_mbind();
    test_pool_numa_parity();
    std::printf("numa_plan_test: PASS\n");
    return 0;
}
