# Mistral 5 Nano 95B (NemoChonk-Nano-95B-A7B) on Tesla V100 (`sm_70`)

Ported from upstream `Niko1221/Strata` (`v0.2.36.1`, `69332f62e`) into `Strata-V100` with Volta `sm_70`, AVX1, and dual-socket NUMA support.

## Executables

Both binaries are built automatically when `STRATA_BUILD_NEMOCHONK=ON` (default on CUDA builds):

1. **`ncx`** — Native `.strata` v3.1 pack runtime (`NemoChonk-Nano-95B-A7B-Ultra.strata` 47.22 GiB / `Compact.strata` 35.53 GiB + `DMTP5.strata` + `Vision.strata`).
   - Full Volta `sm_70` profile (`ArchClass::VOLTA` in `src/nemochonk/ncx/ncx_arch.hpp`): FP16 WMMA Tensor Core trunk & grouped experts (`ncx_oldtc.cuh`, `ncx_oldtc_experts.cuh`), `trunk_dp` (`__dp4a`), `expert_i8=2`, Fast Partial-MTP (`DMTP-5`), borrowed PP 4096, `cpu_off_pool_frac=0.35`.
   - CPU cold-expert SIMD: runtime-dispatched **AVX1** (`ncx_cpu_expert_avx1.inc`), AVX2, AVX-512, AVX-512 VNNI, scalar.
   - Multi-socket Linux NUMA placement (`src/nemochonk/ncx/ncx_numa.hpp`): supports `auto`, `isolate`, `sharded`, and **`mirror`** (`--numa-policy mirror`, `NCX_NUMA_POLICY=mirror`, or `STRATA_NUMA_POLICY=mirror`) — keeping primary pinned/pageable slabs on GPU 0's NUMA node while creating read-only local DRAM mirrors on remote sockets and pinning `NcxCpuExpertPool` workers per socket (zero cross-socket QPI/UPI traffic); also supports `--numa-node N`, `NCX_NUMA_NODE=N`, and `STRATA_NUMA_EXPERTS=n0,n1`.
   - Supports `--serve` (for `serve/server.py`) and `--peer-pool` (multi-GPU).

2. **`strata-nemochonk`** (`src/nemochonk/nc_main.cpp`) — Standalone zero-GGML runtime for **GGUF** (19 quant formats, including `UD-Q8_K_XL`, `Q4_K_M`, etc.) and **HF Safetensors** (`params.json` + `tekken.json` + `consolidated-*.safetensors`).
   - Built-in OpenAI-compatible HTTP+SSE server (`--port 8080`) and `--serve` protocol.
   - CPU cold-expert SIMD: runtime-dispatched AVX2+FMA+F16C, **AVX1+SSSE3+SSE4.1** ([`nc_cpu_mxfp4_avx1.cpp`](../src/nemochonk/nc_cpu_mxfp4_avx1.cpp) — covers `MXFP4`, **`Q8_0`**, `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `f32→q8_1`, `f32→bf16`), ARM64 NEON, scalar.
   - Volta `sm_70` `Q8_0` GPU optimizations: FP16 WMMA `m16n16k16` grouped MoE prefill (`STRATA_Q8_MOE_TC=1`, default on), fused `T=1` GDP decode (`nc_gdp_t1_fused` with GGUF `neg_exp_a_prebaked`/`hh_outer` support, `STRATA_GDP_T1_FUSED=1`), `M <= 8` DP4A GEMV + chunked fallback + CUDA Graphs up to `chunk <= 8`, optional `STRATA_NC_FP16_DENSE_CACHE_MIB=<N>` pre-reserved FP16 dense prefill cache, and lightweight anti-thrashing adaptive LRU promotion (`STRATA_NC_ADAPT_PROMOTE=1`).
   - Multi-socket Linux NUMA placement & **NUMA Mirror** (`--numa-policy mirror`, `STRATA_NUMA_POLICY=mirror`, `NCX_NUMA_POLICY=mirror`, `--numa-node N`): mirrors all MoE `host_arena` expert buffers (MXFP4, K-quants, `S4_K`/`S3_K`/`S2_K`) onto every remote NUMA socket and pins `CpuMxfp4Pool` workers per socket.
   - Host-RAM conversation cache (`--conversation-cache-mib N`, `--conversation-cache-slots N`, `--conversation-cache-min-tokens N`, or `STRATA_CONV_CACHE_MIB=N` / `NC_CONV_CACHE_MIB=N`): parks full DSA KV + GDP recurrent checkpoints + MTP KV in host RAM when switching chats and restores over PCIe on return.
   - Vision projector on CPU (`--mmproj PATH --mmproj-cpu` / `--vision-mode cpu`, `STRATA_MMPROJ_CPU=1`, or `"vision_device": "cpu"` in serve config): runs Pixtral vision encoding 100% on multi-threaded CPU (0 bytes of VRAM), with automatic CPU fallback if temporary GPU vision allocation fails.
   - Hybrid PCIe + CPU cold-expert prefill (`STRATA_PCIE_COLD_CPU_PCT=0..100`, default `20`): when PCIe cold-expert prefill is active on `sm_70`, offloads the smallest-bucket `N%` of cold experts to the CPU pool in parallel with GPU PCIe streaming (`0` = 100% GPU PCIe, `100` = 100% CPU).
   - Prefill expert-cache borrowing (`--prefill auto` / `--prefill auto:32768`, `--no-prefill-borrow`, `STRATA_PREFILL_LEND_PCT=85`): analogous to Qwen4, keeps permanently owned decode scratch compact (`256` rows) so maximum VRAM goes to hot experts, borrows the tail of the expert VRAM cache for large prefill chunks (up to `N` tokens, including DFlash2 feature-tap buffers when `--dflash2` is active), and restores the evicted slots over PCIe immediately after prefill (also supported as `--prefill auto[:N]` in `ncx`).
   - **DFlash2 & Hybrid `DFlash2 + MTP + Suffix + Lookup-Chain` speculative decoding** (`--dflash2 DIR`, `--dflash2-block N`, `--dflash2-q8 all|proj|codebook|off`, `--mtp 0|1|PATH`, `--mtp-max-t N`, `--spec N`, `--spec-min-p F`, `--spec-long-ctx N`, `--suffix-draft N`, `--lookup-chain N`, `--lookup-chain-min M`, `--hybrid-mode auto|dflash2|mtp|long-ctx`, `STRATA_HYBRID_ALTERNATE=1`, `STRATA_DECODE_TIMING=1`): supports `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`block_readout` taps `[0, 10, 19, 29, 39]`, `conv_kernel_size=4`, `no_rope_layers=[4]`, `full_attention` layer 4, lossless greedy + exact rejection sampling) both standalone and in hybrid arbitration with MTP + Suffix Lookup via `DraftPolicy`, with optional on-the-fly `Q8_32` DP4A quantization (`--dflash2-q8 all`, cutting DFlash2 weight VRAM from `1.84 GiB` to `~0.98 GiB` to free ~870 MiB for hot MoE experts). Unified CLI flags (`--gpu`, `--max-context`, `--pool-workers`, `--vram-elastic`, `--temperature`, `--max-new`, `--vram-reserve-mib`, `--kv int8|q8_0|q4_0|bf16`, `--suffix-draft`, `--mtp-max-t`) match `strata` (legacy aliases `--ctx`, `--cpu-threads`, `--elastic`, `--temp`, `--gen`, `--vram-reserve-gb`, `--lookup`, `--mtp-depth` remain accepted). Note: on conversation/prefix cache restore (`reuse_prefix()`), DFlash2 resets its context ring and starts a fresh draft history (100% lossless; in hybrid `--dflash2 + --mtp` mode, `DraftPolicy` naturally favors MTP until the DFlash2 ring refills).

## Build (Linux V100 / CUDA 12.x)

CUDA 12.x is required for `sm_70` (CUDA 13 dropped Volta).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_BUILD_NEMOCHONK=ON
cmake --build build --target ncx strata-nemochonk nc_unit_test ncx_cpu_expert_test ncx_vision_test -j
ctest --test-dir build -R "nc_unit_test|ncx_image_cap" --output-on-failure
./build/src/nemochonk/ncx_cpu_expert_test
```

## Usage

### 1. `.strata` pack via `serve/server.py` (OpenAI / Anthropic / Responses API)

Run `serve/server.py` with a config pointing to `build/src/nemochonk/ncx` (`"arch": "nemochonk"`), `NemoChonk-Nano-95B-A7B-Compact.strata` (or `Ultra`), and optional `DMTP5.strata` / `Vision.strata`.

NUMA tuning on dual-socket V100 servers:
```bash
# Auto-bind RAM expert tiers to GPU 0's NUMA node (default on multi-node Linux)
./build/src/nemochonk/ncx serve --model /path/to/NemoChonk-Nano-95B-A7B-Compact.strata --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata

# Explicit node or uneven expert-count sharding across sockets (GPU node first)
STRATA_NUMA_EXPERTS=3000,11336 ./build/src/nemochonk/ncx serve --model ...
```

### 2. GGUF / Safetensors with built-in HTTP server

```bash
./build/src/nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Q4_K_M.gguf \
  --port 8080 --host 0.0.0.0
```
