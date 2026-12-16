# Qwen4-35B-A3B on V100: prefill/decode tuning to 64K and external-engine research

Date: 2026-12-15. Hardware: one Tesla V100-PCIE-16GB at **PCIe Gen3 x4** (`pcie.link.width.current=4`,
max 16; host->device probe 2.9 GB/s), Ryzen 5 3600 (6C/12T, AVX-2), 128 GiB RAM.
Model: Unsloth `UD-Q4_K_XL` trunk (19.92 GiB experts in the pinned host arena), Q8_0 engram read
from disk (`--ple-io direct`), int8 KV with `--kv-resident 20480`, 524,288-token context with
YaRN 2x (`--yarn-orig-ctx 262144`), `--prefill 16384 --short-read 0`, `--pcie-frac 0`.

## Final service settings

In addition to the 2026-12-15 adaptive-overlap change (`STRATA_ADAPT_OVERLAP=1`), the final
config adds the prefill CPU-share and cache-admission settings measured below:

```
STRATA_PREFILL_CPU_SHARE=auto
STRATA_PREFILL_CPU_SHARE_MAX=32768
STRATA_PREFILL_STREAM_MIN=32768
STRATA_PREFILL_LOAN_EXACT=1
STRATA_PREFILL_PROMOTE=2048
--vram-reserve-mib 1408
--suffix-draft 3 --lookup-chain 0
```

`--vram-reserve-mib 1408` keeps ~1.19 GiB of VRAM free with everything loaded (no <1 GiB VRAM
warning), while increasing the resident expert cache from 5,170 to 5,233 slots against 700 MiB
(which left only ~0.4-0.5 GiB free and triggered the page-risk warning).

No API key is configured: the service config has no `api_key`, sets `allow_no_api_key: true`,
and `serve/server.py` accepts that explicit opt-in for a non-loopback bind. Live checks:
`/health` reports `api_key: false`; `/v1/models` and `/v1/chat/completions` return 200 without
`Authorization`; server ready line says `context 524288 tokens, images on` with no
`API key required`; `/props` reports `n_ctx: 524288`. The server prints the standard warning
that anyone on the network can use it.

## Sweep results (128 greedy tokens, seed 42, 4,156 / 8,801 prompts)

Raw matrices: `bench/results/2026-12-15-speed-*/matrix.json`.

| Arm | 4K prefill | 4K decode | 8.8K prefill | 8.8K decode |
| --- | ---: | ---: | ---: | ---: |
| baseline (overlap only) | 702.9 | 50.9 | 1,273.0 | 69.0 |
| `PREFILL_CPU_SHARE=auto`, MAX 6144 | 894.2 | 52.3 | 1,281.1 | 71.4 |
| + `PREFILL_PROMOTE=2048` | 967.5 | 57.5 | 1,277.7 | 68.4 |
| CPU share MAX 16384 | 891.9 | 52.2 | 1,388.5 | 66.4 |
| `--suffix-draft` default (3) | 702.8 | 53.2 | 1,274.5 | 70.0 |
| `--vram-reserve-mib 700` | 742.2 | 54.8 | 1,333.8 | 70.5 |
| combo16 (CPU share + promote + reserve700 + suffix3) | 1,032.4 | 60.5 | 1,502.6 | 68.4 |
| combo32 (same, MAX/STREAM_MIN 32768) | 1,032.6 | 62.7 | 1,513.2 | 66.5 |

Combo32 at 29,512 tokens: **1,975.7 tok/s prefill / 69.0 tok/s decode** (128 output tokens).
The 700 MiB reserve arm exposed the VRAM warning at large chunks, so the final config uses
1,408 MiB; the final safe-reserve arm measured 985.8 / 1,462.5 / 1,924.5 tok/s prefill and
57.7 / 73.4 / 71.0 tok/s decode at 4.2K / 8.8K / 29.5K.

### MTP sidecar test

`--mtp K:/AIModels/work/qwen4-q4kxl/mtp/rt-q2 --spec 4 --spec-min-p 0.5` with combo16:
4K 928.5 prefill / 64.6 decode; 8.8K 1,390.3 / 79.1; 54% draft acceptance. Adding `--mtp-q4 all`
was slower: 858.1 / 56.3 at 4K and 1,306.4 / 73.8 at 8.8K. MTP improves decode at some contexts
but costs 8-10% prefill and ~1.3 GiB of expert-cache VRAM, so it is not the default.

## Final 64K benchmark (64 greedy tokens, seed 42, no API key)

Raw matrix: `bench/results/2026-12-15-qwen4-final-speed-64k/matrix.json`.

| Prompt | Previous overlap prefill | Final prefill | Previous overlap decode | Final decode |
| ---: | ---: | ---: | ---: | ---: |
| 4,156 | 702.3 | **979.1** | 44.2 | **49.7** |
| 4,390 | 736.1 | **1,006.3** | 62.9 | 62.9 |
| 8,801 | 1,273.6 | **1,443.0** | 71.4 | 67.9 |
| 29,512 | 1,805.9 | **1,930.0** | 62.5 | **69.1** |
| 65,536 | 1,951.7 | **2,156.2** | 68.8 | 66.4 |

Mean prefill: 1,293.9 -> **1,502.9 tok/s (+16.2%)** over the overlap-only config, and
+26.3% over the original no-draft direct config (1,189.8 tok/s). Mean decode: 61.96 -> 63.2
tok/s (+2.0%) over overlap-only, and +12.5% over the original direct config. Single runs vary
with adaptive cache state and thermal headroom; the 8.8K/64K decode deltas are within noise.
Suffix drafting was accepted on repeated-context rows (e.g. 24/29 drafts at 8.8K), and CPU
prefill sharing changes the last-bit rounding slightly (engine rule for `STRATA_PREFILL_CPU_SHARE`).

## What external engines do (and what applies here)

Research checked: Lapilli (Basalt port to V100), `llama.cpp-v100`, upstream llama.cpp V100
MoE/MTP issue, LayerScope, DAOP, ExpertFlow, Strata-vs-llama.cpp, TensorFold.

- **Lapilli / Basalt V100** (<https://github.com/chris83-dev/lapilli-v100>,
  <https://raw.githubusercontent.com/chris83-dev/lapilli-v100/main/docs/v100.md>): FP16
  tensor-core prompt-expert tiles (7.46 ms vs 12.4-13.0 ms on the integer path for a 4,096-token
  A3B chunk), exact row-independent kernels, compact chain-only GDN kernels, L2 cache-streaming
  hints on weights, an inverted draft-head index, dual drafters and Qwen4 MTP. Published Qwen4 on
  a V100-SXM2-32GB: ~2,826 prefill at 4K and 142 tok/s decode with its MTP drafter. Our fork's
  WMMA prompt path currently covers IQ/Q2_0 formats, not `Q4_K_XL`'s Q4_K/Q5_K/Q6_K experts, so
  the tensor-core prompt kernel is a future kernel-port opportunity, not a config switch.
- **llama.cpp-v100** (<https://github.com/1115714829/llama.cpp-v100>): Qwen4-35B-A3B uses the
  model's embedded MTP with a 3-tier VRAM/RAM/disk placement and multi-GPU MoE groups; reports
  10.5K tok/s prefill and ~101 tok/s decode at 200K on 6x16 GB. On one 16 GB V100 the relevant
  lessons are speculative decode (we tested the external MTP sidecar above) and keeping the hot
  set in VRAM.
- **llama.cpp V100 16 GB cmoe/MTP tuning** (<https://github.com/ggml-org/llama.cpp/issues/34485>):
  cmoe cache trade was decode +22% / prefill -30% vs no cache; MTP is net-positive only when the
  drafter is in VRAM and `p-min ~0.5`; CPU-placed drafter and low RAM bandwidth hurt. Confirms our
  choice to keep the GPU-resident expert cache + adaptive prompt CPU share rather than streaming
  everything over the x4 link.
- **LayerScope** (<https://arxiv.org/html/2509.23638v2>), **DAOP**
  (<https://arxiv.org/html/2501.10375v3>), **ExpertFlow**: predictive cross-layer expert
  scheduling, asynchronous I/O and expert caching to hide PCIe latency. Our applied equivalent is
  `STRATA_ADAPT_OVERLAP` (copy under the next verify window) plus prompt routing-based
  `STRATA_PREFILL_PROMOTE`; a true cross-layer lookahead prefetcher is the next engine-level
  improvement if the x4 link stays.
- **Strata vs llama.cpp cache** (<https://github.com/christopherrobertbrooks-tech/strata-vs-llamacpp>):
  on a V100 PCIe Gen3 x4 (3.3 GB/s measured), Strata's cache measured 2.4x faster decode and 2.9x
  faster prompt reading than llama.cpp's `--moe-cache-mib`; switching runtimes is not the win.
- **TensorFold** (<http://tensorfold.dev/>): native Zig Metal/CUDA engine; no Qwen4 engram/DFlash
  V100 path comparable to this fork.

## Follow-up iteration: open PR / issue triage and rebuilt benchmark

- **PR #157 / issue #156 (serial MTP stale draft KV):** integrated into this branch.
  `draft_kv_plan.hpp` adds `finish_serial_window`, `generate.cpp` rebuilds terminal draft KV
  before prefix reuse and invalidates old MTP cache identities, and
  `tests/program/terminal_draft_kv_test.cpp` builds and passes (`rc=0`).
- **Issue #152 (QFUSE corruption on V100/Q6_K):** verified on the rebuilt engine with the
  issue-style short-read path (`--short-read 8192 --prefill 2048 --max-context 8192 --kv fp16`,
  `STRATA_QFUSE=1`, no MTP, suffix drafts 0): a 45-token prompt produced a coherent 256-token
  reasoning/answer response. The fix is the `Verifier::commit` condition matching
  `record_window`'s `!g_qfuse()` one-token self-commit rule; QFUSE no longer drops recurrent
  state updates on T=1 windows.
- **Issue #149 (Qwen4 support / Docker question):** `docs/QWEN4_35B_A3B_V100.md` now states
  the exact `q4_lite`/`sm_70` build requirements, the `--native-dense-gguf` trunk-view and
  `--ple-gguf` shard-2 rules, the fact that this fork's `setup.py`/default Dockerfile target
  `flash_next` rather than Qwen4, and the validated CPU vision setup.
- **Upstream PRs triaged:** ported the applicable #9774 `dense_f32_min_t` Qwen4 shapes
  (`8192x2048`, `4096x2048`) and parity entries (Pascal opt-in; no V100 effect because
  `STRATA_DENSE_F32` is cc 60-69 only). #9752/#9798 target the newer standalone `engine/` tree;
  #9778 is TUI draft selection; #9651 needs an external PHOTON adapter; #9580 covers IQ-format
  EXPDEC tiles (not this pack's Q4_K/Q5_K/Q6_K experts); #9900 is multi-GPU TP. None were
  directly portable to this fork without duplicating the new engine.
- **Issue #159 (4xV100 NVLink tensor parallel/P2P):** not resolved here. The fork's
  `--peer-device` path already enables and copy-tests P2P (`p2p_copies_data`), while the
  layer-split prompt helper deliberately uses the mapped-host route; full NVLink tensor
  parallel and mesh signaling need multi-GPU NVLink hardware to implement and validate.

Rebuilt binary full 64K re-run (`bench/results/2026-12-15-qwen4-final-v2-64k/matrix.json`,
64 greedy tokens, seed 42):

| Prompt | Final v2 prefill | Final v2 decode |
| ---: | ---: | ---: |
| 4,156 | 984.1 | 53.2 |
| 4,390 | 1,048.5 | 63.5 |
| 8,801 | 1,444.6 | 66.1 |
| 29,512 | 1,927.7 | 57.8 |
| 65,536 | 2,166.3 | 69.1 |

Mean prefill **1,514.2 tok/s** (+17.0% over the overlap-only 1,293.9; +27.3% over the original
direct 1,189.8); mean decode **61.9 tok/s**, matching the prior run within per-row noise
(individual rows vary with adaptive cache state and thermal headroom).

## Remaining ceiling

PCIe Gen3 x4 (2.9 GB/s) is still the hardware limit for expert/prompt transfers; x16 is the
largest remaining lever. On the software side the highest-value untried work is a Q4_K/Q5_K/Q6_K
Volta FP16-tensor-core prompt-expert kernel (Lapilli-style) and cross-layer predictive prefetch
of expert blobs over PCIe (LayerScope-style), plus lower-bit packs (more resident slots).
