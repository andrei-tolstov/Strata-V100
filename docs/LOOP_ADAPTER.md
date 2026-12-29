# Qwen4 / Qwen3.8-Flash-Next Loop Adapter & Adaptive Early-Exit (`commit_p1`)

This document describes the recurrent-depth **Loop Adapter** subsystem in `Strata-V100`
(`include/strata/kernels/loop_adapter.hpp`, `src/kernels/cuda/loop_adapter.cu`, `src/core/verify.cpp`,
`src/prefill/prefill.cpp`, `src/program/generate.cpp`, `serve/server.py`).

## Supported Adapter Formats

All formats are **opt-in** via `--loop-adapter FILE` (zero overhead and byte-identical when unloaded):

1. **Open-Channel v4 MLX Bundles (`sliderforthewin/Looped-Qwen4-35B-A3B` v2.2 & `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`)**
   - Files: `loop_adapter_mlx.safetensors` + sibling `loop_adapter_mlx.json` (23.9 MB, 11.75M params, zero-LoRA).
   - Auto-detected by `workspace_entry.entry_a_t` tensor keys.
   - Features: `delta_rms_match` (per-stream RMS-matched low-rank deltas + `tanh` gates), `s_hat_mode`
     (`rms_match` / `mul_ref_rms`), sparse cross-pass mixers (`L15, L19, L23, L27`), and optional
     `cache_policy: "commit_p1"` + 4-stream HC syndrome adaptive early-exit.
2. **Official Strata Dual-Coda (`strata_dual_coda_loop_v1`, `Qwen4-35B-A3B-Loop.safetensors`)**
   - Auto-detected by `meta.cd_omega`.
   - Core `[12, 28)`, coda `[28, 40)`, `T ∈ {2, 3}`, anchor entry, SiLU diff mixer, block-output `kAttn`/`kMlp`
     LoRAs (scale `0.25`), `--loop-coda universal|compact`, and sticky `</think>` (`248069`) coda attenuation.
3. **Legacy / `alesha-v3` (`gated_workspace`)**
   - `HCWorkspaceEntry` + `HCCrossPassMixer` (supports sparse mixers) + 13 projection LoRAs with
     HF→GGUF GDN value-head tiling (`vhead_reorder`) and automatic zero-LoRA skipping (Phase-A checkpoints).

## Adaptive Mode (`commit_p1` + 4-Stream HC Syndrome)

Ported from `Rapid-MLX` PR `#6137` (`adaptive-looped-qwen4-35b-4bit`) for NVIDIA CUDA / Tesla V100:

- **1× Pass-1 Anchor Cache (`cache_policy: "commit_p1"`):**
  Only Pass 1 (`pass = 0`) commits permanent QSA KV-cache, QSA indexer, and GDN recurrent states
  (`loop_extra_gdn_slots == 0`, `loop_extra_qsa_slots == 0`, saving **66.7%** middle-core cache VRAM).
  Passes 2 and 3 execute against snapshots of pre-step state and restore Pass-1 committed K/V before Coda.
- **Zero-Parameter 4-Stream HC Syndrome (`loop_hc_syndrome`):**
  At the core exit (`L27`), each token computes in FP32 without calling `lm_head`:
  $$u_a = \frac{h_a}{\sqrt{\|h_a\|_2^2 + 10^{-12}}}, \qquad s = 4 - \frac{1}{4}\left\|\sum_{a=0}^{3} u_a\right\|_2^2 \in [0, 4]$$
  - If $s_1 \le \tau_1$ (`default 2.536153`): exit after Pass 1 (`T = 1`, 40 layers).
  - If $s_2 \le \tau_2$ (`default 2.607781`): exit after Pass 2 (`T = 2`, 56 layers).
  - Otherwise: run Pass 3 (`T = 3`, 72 effective layers).
- **4-Segment CUDA Graphs (Decode `T = 1` and Opt-In Speculative `T = 1..max_t`):**
  `Verifier::capture_adaptive` captures 4 independent CUDA graphs per window size (`Prelude+P0+syn`,
  `Core P1+syn`, `Core P2`, `Coda+Head`) so early-exiting tokens skip Pass 2 / Pass 3 while preserving full
  CUDA Graph speed on V100.
  - By default (`--loop-adaptive` without `--loop-adaptive-spec`), speculative drafters are disabled so decode
    runs at `T = 1` with zero-overhead per-token early exit.
  - With opt-in `--loop-adaptive-spec` (`STRATA_LOOP_ADAPTIVE_SPEC=1`), `--mtp`, `--suffix-draft`, and
    `--lookup-chain` remain active alongside `--loop-adaptive`. Inside each `T > 1` window, `commit_p1` extra
    passes evaluate GDN via `gdn_conv_l2_multi(qkv_prev=pass0)` + `gdn_step_norm_cp1_multi` (preserving Pass-1
    state progression across `0..t-1` without mutating `state`) and QSA via per-token Pass-1 K/V + indexer
    isolation, while early-exiting rows are frozen into `R_adp_final_` via `loop_copy_masked_rows` and restored
    right before Coda (`seg 3`). Both greedy decode and sampled coupled rejection
    (`STRATA_SPEC_COUPLED=1 STRATA_SPEC_PROB=1`) are supported, and `LoopAdaptiveStats` counts only accepted
    decode tokens (`0..n_keep-1`). (`--dflash2` and `--spec-split` are automatically disabled when
    `--loop-adaptive-spec` is active.)

## CLI Flags & Environment Variables

| CLI Flag | Env Variable (`serve/server.py`) | Default | Description |
|---|---|---|---|
| `--loop-adapter PATH` | `STRATA_LOOP_ADAPTER` | off | Path to `.safetensors` adapter (reads sibling `.json` if present) |
| `--loop-passes N` | `STRATA_LOOP_PASSES` | `2` (`3` if `--loop-adaptive`) | Core passes `T ∈ [2, 8]` |
| `--loop-adaptive` / `--no-loop-adaptive` | `STRATA_LOOP_ADAPTIVE` (`1`/`0`) | manifest | Enable or disable HC syndrome early-exit (`commit_p1`, `T = 3`) |
| `--loop-adaptive-spec` | `STRATA_LOOP_ADAPTIVE_SPEC` (`1`/`0`) | `0` (off) | Opt-in: keep `--mtp`/`--suffix-draft`/`--lookup-chain` active with `--loop-adaptive` (`--spec 2..4` recommended) |
| `--loop-tau-p1 F` / `--loop-tau-p2 F` | `STRATA_LOOP_TAU_P1` / `STRATA_LOOP_TAU_P2` | `2.536153` / `2.607781` | Override adaptive early-exit syndrome thresholds |
| `--loop-coda universal\|compact` | `STRATA_LOOP_CODA` | `universal` | Dual-coda LoRA branch (`strata_dual_coda_loop_v1`) |
| `--loop-cd-omega F` | `STRATA_LOOP_CD_OMEGA` | `0.0` | LoopCD-Hidden extrapolation strength |
| `--loop-cd-thinking` | `STRATA_LOOP_CD_THINKING` (`1`/`0`) | `0` | Gate LoopCD-Hidden to active `<think>...</think>` spans |
| `--loop-pullback b2plus\|c0,c1,c2,c3` | `STRATA_LOOP_PULLBACK` | off | B2+ pullback extrapolation at coda entry (`T = 2`) |

## Example Commands

```bash
# Adaptive Looped Qwen4-35B-A3B (1x KV cache, 4-segment CUDA Graph early exit, T=1)
strata --pack /models/pack \
  --loop-adapter /models/loop_adaptive/loop_adapter_mlx.safetensors \
  --loop-passes 3 --loop-adaptive --tokens "1,2,3"

# Adaptive + MTP Speculative Decoding (opt-in --loop-adaptive-spec, fastest on V100 at --spec 3)
strata --pack /models/pack \
  --loop-adapter /models/loop_adaptive/loop_adapter_mlx.safetensors \
  --loop-passes 3 --loop-adaptive --loop-adaptive-spec \
  --mtp /models/mtp/rt --spec 3 --spec-min-p 0.50 --tokens "1,2,3"

# Fixed Max-Depth T=3 (1x commit_p1 cache, adaptive disabled)
strata --pack /models/pack \
  --loop-adapter /models/loop_adaptive/loop_adapter_mlx.safetensors \
  --loop-passes 3 --no-loop-adaptive --tokens "1,2,3"

# Official Strata Dual-Coda Loop Adapter
strata --pack /models/pack \
  --loop-adapter /models/Qwen4-35B-A3B-Loop.safetensors \
  --loop-passes 2 --loop-coda universal --tokens "1,2,3"
```

## Measured V100 32GB Results (`Qwen4-35B-A3B` `UD-Q8_K_XL` + `Adaptive-Looped-Qwen4-35B-A3B`)

Measured on Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.8.1) + 2× Xeon E5-2696 v2 (`AVX1`), 128 generated tokens (Dijkstra algorithm prompt, `--kv int8`, `--expert-cache auto`, `--pool-workers 19`, `--spec-min-p 0.50`, V100 production env flags):

| Mode | Decode (`tok/s`) | Speedup vs Fixed `T=3`+MTP | Expert cache | Pass distribution (accepted) |
|---|---:|---:|---|---|
| **Adaptive + MTP (`--loop-adaptive-spec --spec 3`)** | **73.57** | **+23.5%** (**+20.6%** vs `T=1`) | `8,440` slots (`26.27 GiB`, 1× KV) | `p1=39.1%, p2=25.8%, p3=35.2%` (`avg_T=1.96`) |
| Adaptive + MTP (`--loop-adaptive-spec --spec 4`) | 72.77 | +22.2% (+19.3% vs `T=1`) | `8,440` slots (`26.27 GiB`, 1× KV) | `p1=39.8%, p2=25.8%, p3=34.4%` (`avg_T=1.95`) |
| Adaptive + MTP (`--loop-adaptive-spec --spec 2`) | 70.98 | +19.2% (+16.4% vs `T=1`) | `8,440` slots (`26.27 GiB`, 1× KV) | `p1=43.4%, p2=29.5%, p3=27.1%` (`avg_T=1.84`) |
| Adaptive `T=1` (`--loop-adaptive`, no spec) | 60.98 | +2.4% (1.00× base) | `8,926` slots (`27.78 GiB`, 1× KV) | `p1=37.5%, p2=32.8%, p3=29.7%` (`avg_T=1.92`) |
| Fixed Max-Depth `T=3` + MTP (`--no-loop-adaptive --spec 4`) | 59.55 | 1.00× | `8,440` slots (`26.27 GiB`, 1× KV) | `p3=100%` (`avg_T=3.00`) |
| Fixed Max-Depth `T=3` (`--no-loop-adaptive`, `T=1`) | 46.81 | 0.79× | `8,926` slots (`27.78 GiB`, 1× KV) | `p3=100%` (`avg_T=3.00`) |
| Sampled + Coupled (`--loop-adaptive-spec --spec 3 --temperature 0.7`, 64 tok) | 58.79 | — | `8,440` slots (`26.27 GiB`, 1× KV) | `p1=31.2%, p2=20.3%, p3=48.4%` (`avg_T=2.17`) |

Long-prompt prefill (`808` tokens, `stream_all=true`, `--prefill auto`): `939.3 tok/s` (`--kv int8`), `932.1 tok/s` (`--kv q4_0`), `931.3 tok/s` (`--kv k8v4`). Exact `commit_p1` GDN/QSA isolation achieves `118/128` greedy prefix parity on Fixed `T=3` `--spec 4` vs `T=1` under exact single-row flags (`STRATA_DEC_BATCH=0 STRATA_SM70_PERF=0 STRATA_HC_V100=0 STRATA_QFUSE=0`; `loop_adapter_test` verifies bit-exact `memcmp == 0` parity of `gdn_conv_l2_multi(qkv_prev)` + `gdn_step_norm_cp1_multi`).
