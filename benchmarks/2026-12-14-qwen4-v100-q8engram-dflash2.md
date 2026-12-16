# Qwen4-35B-A3B UD-Q4_K_XL + Q8_0 engram on Tesla V100: DFlash2 and QFUSE one-token fix

Date: 2026-12-14. Hardware: one Tesla V100-PCIE-16GB (PCIe 3.0 x16), 128 GiB host RAM,
Windows 11, CUDA 12.6. Branch based on `jmnargi/Strata-V100` `main` (`2f5196bc1`, 9 Dec 2026)
with the `feat/dflash2-speculative-decode` work merged locally.

## Model and serving balance

- Trunk: `Qwen4-35B-A3B-UD-Q4_K_XL` split copy (`trunk40`), native experts 19.92 GiB in host RAM.
- N-gram / per-layer embedding: `unsloth/Qwen4-35B-A3B-GGUF` Q8_0 engram
  (`Qwen4-35B-A3B-engram-Q8_0.gguf_file`, 21 GiB), read from disk with `--ple-io direct`
  (no whole-table RAM lock).
- GPU: native dense weights + `--expert-cache auto` (10.06 GiB cache with no drafter, 9.14 GiB
  with DFlash2 795 MiB loaded), int8 KV (`--kv int8`), `--kv-resident 20480` cells per QSA
  layer in VRAM and the rest pinned in host RAM (about 2.8 GiB for KV at 524K tokens).
- Context: 524,288 tokens using YaRN `--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144`.
- Vision: `strata-vision` on CPU (6 threads), loaded in 0.7 s, with the BF16 mmproj.
- API: `model_name: local`, `host: 0.0.0.0`, `port: 8092`, `api_key: 123`.

## QFUSE one-token correctness fix

`Verifier::record_window` disables one-token self-commit when `STRATA_QFUSE=1`
(`self_commit = T == 1 && ... && !g_qfuse() && one_token_self_commit()`), but
`Verifier::commit` still skipped the commit graph whenever `last_t_ == 1` and
`one_token_self_commit()` was true. The one-token window therefore did not advance its recurrent
state, and QFUSE decode with no drafter produced incoherent text. `Verifier::commit` now uses the
same condition as `record_window` (also excluding `batch_rec_`). Verified with greedy prompts:
the fixed QFUSE=1 output matches the QFUSE=0 output, and DFlash2 block-4 greedy output matches the
fixed no-draft output.

## Benchmark method

`bench/run_v100_bench.py` against the live server, `--seed 42`, 64 greedy output tokens per row,
single run per size. Tokens totals are the script's exact ~4K/4.4K/8.8K/29.5K/65.5K rows. Prefill
=`prompt_tok_s`, decode=`decode_tok_s`.

### Final config (Q8_0 engram on disk, `--ple-io direct`, prefill 16384)

Raw matrices: `bench/results/2026-12-14-qwen4-nodraft-qfuse1-direct-pf16k-64k/` and
`bench/results/2026-12-14-qwen4-dflash2-b4-direct-pf16k-64k/`.

| Prompt | No draft prefill | No draft decode | DFlash2 b4 prefill | DFlash2 b4 decode |
| ---: | ---: | ---: | ---: | ---: |
| 4,156 | 702.4 | 44.6 | 661.7 | 32.6 |
| 4,390 | 736.2 | 53.5 | 693.7 | 46.3 |
| 8,801 | 1,273.6 | 57.9 | 1,210.0 | 61.0 |
| 29,512 | 1,744.6 | 66.9 | 1,730.7 | 61.0 |
| 65,536 | 1,491.8 | 58.0 | 1,813.2 | 67.7 |

### RAM-locked engram comparison (`--ple-io ram`, same fixed QFUSE binary)

Raw matrices: `bench/results/2026-12-14-qwen4-q8engram-nodraft-qfuse1-fixed-64k/` and
`bench/results/2026-12-14-qwen4-dflash2-b4-fixed-64k/`.

| Prompt | No draft prefill | No draft decode | DFlash2 b4 prefill | DFlash2 b4 decode |
| ---: | ---: | ---: | ---: | ---: |
| 4,156 | 703.5 | 60.0 | 663.6 | 59.2 |
| 4,390 | 736.6 | 53.4 | 695.6 | 57.7 |
| 8,801 | 1,273.8 | 59.5 | 1,212.5 | 80.3 |
| 29,512 | 1,805.7 | 66.9 | 1,733.1 | 55.8 |
| 65,536 | 1,950.0 | 68.8 | 1,870.9 | 78.9 |

### Findings

- Q8_0 engram over the Q4/IQ4_NL table: the earlier IQ4_NL run measured 9.6–16.4 tok/s decode
  (`bench/results/2026-12-14-qwen4-iq4nl-64k/`), while the fixed Q8_0 direct config measures
  32.6–67.7 tok/s and the RAM-locked Q8_0 config 53.4–68.8 tok/s.
- DFlash2 block-8 was mostly slower than the fixed no-draft path (36.4–65.7 tok/s RAM).
  Block-4 (`--dflash2-block 4 --spec 4 --spec-min-p 0`) is much better and can win at 64K:
  +15% RAM decode, +17% direct decode. It costs ~2–4% prefill and loses at 4K–29K in several
  rows, so the recommended default service config leaves DFlash2 off; an optional config/bat
  enables it for long-context decode.
- `--ple-io direct` keeps the 21 GiB table on disk as requested; the OS page cache may still
  hold hot rows. It measured lower decode than `--ple-io ram` in these single runs.
- `--pcie-frac 0.0` beat 0.5 and 1.0 on the 4K quick screen (47.7 against 36.4/34.2 tok/s decode),
  and `--prefill 16384` beat `--prefill 2048` substantially.
- Single-run decode numbers vary with expert cache hit rate and disk/cache state; compare rows
  as indicative, not medians.

## Local scripts

- `start_qwen4_local.bat` -> `qwen4-v100-local.json` (recommended no-draft config).
- `start_qwen4_local_dflash2.bat` -> `qwen4-v100-local-dflash2.json` (DFlash2 block-4 option).
- API: `http://<host-ip>:8092/v1`, bearer key `123`, model name `local`.
