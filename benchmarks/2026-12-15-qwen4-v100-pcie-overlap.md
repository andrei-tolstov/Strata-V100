# Qwen4-35B-A3B on V100: PCIe/cache-copy overlap sweep (2026-12-15)

Hardware: Tesla V100-PCIE-16GB at **PCIe Gen3 x4** (`pcie.link.width.current=4`, max 16;
host-to-device probe **2.9 GB/s**), 128 GiB host RAM. Model: Unsloth `UD-Q4_K_XL` trunk
(19.92 GiB experts in the pinned host arena), Q8_0 engram read from disk (`--ple-io direct`),
`--kv int8 --kv-resident 20480`, `--max-context 524288` with YaRN 2x, `--short-read 0`,
`--prefill 16384`, `--suffix-draft 0 --lookup-chain 0`, `STRATA_QFUSE=1`, `STRATA_SELECT_SIMT=1`,
`STRATA_MMQ_KQ=1`, `STRATA_EXPERT_V2K=1`.

## Diagnosis

- Native expert blobs stay in their GGUF quantized layout in host RAM and VRAM cache slots;
  nothing is unpacked to BF16 on the CPU before PCIe. A GPU PCIe-share miss copies raw
  compressed blob bytes (`FileExpertSource` / `Verifier::fetch_dma`) and the GPU dequantizes
  inline. With `--pcie-frac 0`, no expert weights cross PCIe at all; missed experts run on the
  CPU pool and only activation/result rows cross the link.
- `STRATA_DECODE_TIMING=1` on the baseline showed the real high-volume PCIe traffic was the
  **adaptive cache swaps**: at 4K prompt decode, `adapt wait` averaged 7.6 ms/window with
  ~10.5 swaps/window (`24 swaps/window` in ramp-up windows), while `waitCPU` and PCIe expert
  groups were small. The adaptive tier copies promoted expert blobs from pinned RAM into freed
  VRAM slots (one ~2 MB blob per swap); at 2.9 GB/s and blocking adaptation, this dominates
  short/uncached turns.
- Giving the GPU an explicit share of missed experts over PCIe did not help on this x4 link:
  `--pcie-frac 0.25/0.50` and `--pcie-balance` either matched or regressed versus letting the
  CPU pool compute misses. The probe-selected share is ~0.08 and balance used only
  `0.00-0.01` PCIe experts per layer-window.

## Sweep: 4,156 and 8,801-token prompts, 128 greedy tokens, seed 42

Interleaved single runs; prefill was unchanged by the copy/overlap switches (all ~702 / ~1274
tok/s). Raw matrices: `bench/results/2026-12-15-sweep-*/matrix.json`.

| Arm | Changes | 4K prefill | 4K decode | 8.8K prefill | 8.8K decode |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | `--pcie-frac 0` | 702.8 | 46.3 | 1,273.8 | 68.8 |
| overlap | `STRATA_ADAPT_OVERLAP=1` | 702.6 | **53.1** | 1,273.8 | **70.1** |
| overlap_sigcopy | overlap + `STRATA_ADAPT_SIGNAL=copy` | 702.4 | 53.8 | 1,273.9 | 69.1 |
| overlap_rotate | overlap + `STRATA_EXCHANGE_ROTATE=1` | 702.4 | 54.3 | 1,273.3 | 67.2 |
| overlap_swaps48 | overlap + `--adapt-swaps 48` | 701.7 | 53.7 | 1,272.8 | 69.0 |
| async | `--adapt-async 1` | 702.9 | 53.4 | 1,274.0 | 68.4 |
| async_rotate | async + `STRATA_EXCHANGE_ROTATE=1` | 702.4 | 52.7 | 1,273.3 | 70.6 |
| lag2 | `STRATA_ADAPT_LAG=2` | 702.5 | **55.0** | 1,273.3 | 67.5 |
| balance_auto | no `--pcie-frac`, `STRATA_PCIE_BALANCE=1` | 702.6 | 46.8 | 1,273.5 | 65.2 |
| balance_dma | balance + `--pcie-mode dma` | 702.5 | 47.2 | 1,273.4 | 66.9 |
| frac25_dma | `--pcie-frac 0.25 --pcie-mode dma` | 702.4 | 47.9 | 1,273.3 | 68.9 |
| frac50_dma | `--pcie-frac 0.50 --pcie-mode dma` | 702.6 | 36.3 | 1,273.9 | 56.3 |

`STRATA_ADAPT_OVERLAP=1` removes the blocking `adapt wait` (7.6 ms -> 0.03 ms at 4K; 1.5 ms ->
0.03 ms at 8.8K) by landing each layer's swap copies while the following verify window runs.
It is the most consistent win: +14.7% at 4K and +1.9% at 8.8K in the 128-token A/B, and keeps
the simple host-function signal path on Windows.

## Full 64K benchmark with overlap

`bench/run_v100_bench.py`, 64 greedy tokens, seed 42, final on-disk engram profile with
`STRATA_ADAPT_OVERLAP=1` added to the service config. Raw matrix:
`bench/results/2026-12-15-qwen4-overlap-direct-64k/matrix.json`.

| Prompt | Baseline prefill | Overlap prefill | Baseline decode | Overlap decode |
| ---: | ---: | ---: | ---: | ---: |
| 4,156 | 702.4 | 702.3 | 44.6 | 44.2 |
| 4,390 | 736.2 | 736.1 | 53.5 | 62.9 |
| 8,801 | 1,273.6 | 1,273.6 | 57.9 | 71.4 |
| 29,512 | 1,744.6 | 1,805.9 | 66.9 | 62.5 |
| 65,536 | 1,491.8 | 1,951.7 | 58.0 | 68.8 |

Mean decode across the five rows: 56.2 -> 62.0 tok/s (+10.3%), with the largest gains at
4.4K/8.8K/65.5K (+18%/+23%/+19%); single runs vary with routing/adaptation state, and the
29.5K row regressed slightly in this run. Prefill was unchanged within noise except that the
baseline's 64K prefill outlier did not repeat.

## DFlash2 with overlap

Adding `STRATA_ADAPT_OVERLAP=1` to the optional DFlash2 block-4 config raised its 64-token
decode from 32.6/46.3 to 42.4/50.8 tok/s at 4.2K/8.8K in a quick run
(`bench/results/2026-12-15-dflash2-overlap-quick/matrix.json`). The recommended primary
service config still leaves DFlash2 off because no-draft overlap is faster at 4K-29K.

## Service config change

Both `qwen4-v100-local.json` and `qwen4-v100-local-dflash2.json` now set
`STRATA_ADAPT_OVERLAP=1`; no engine rebuild is needed. Keep `--pcie-frac 0` on this x4 host.
The remaining bottleneck is the physical Gen3 x4 link; moving the card to a physical x16 slot
is still the only way to remove the 2.9 GB/s ceiling for non-overlappable transfers.
