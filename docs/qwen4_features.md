# Фичи ускорения Decode и Prefill в Qwen4 (Strata) и сравнение ядер с NemoChonk

Документ содержит:
1. Полную инвентаризацию механизмов ускорения **Decode** в основном движке Qwen4 (`Flash-Next`).
2. Полную инвентаризацию механизмов ускорения **Prefill** в Qwen4.
3. Покомпонентное сравнение ядер **Qwen4**, **`ncx`** (`.strata` pack runtime) и **`strata-nemochonk`** (GGUF / Safetensors runtime).
4. Ранжированный список фич, которые можно перенести в **`strata-nemochonk`** с оценкой сложности и ожидаемого прироста на **Tesla V100 (`sm_70`) + 2×CPU (AVX1 / AVX2)**.

---

## 1. Фичи ускорения Decode в Qwen4

### 1.1. Квантованные GEMV, DP4A, Interleaved MMVQ и Volta-стек (`sm_70`)
- **Volta Master Stack (`STRATA_SM70_PERF`, `STRATA_SM70_TABLE`)** — `src/core/nv_defaults.cpp`:
  - На `sm_70` автоматически включает стек из 15 оптимизаций (`STRATA_SM70_TABLE=1`, `STRATA_DEQUANT_WIDE=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_PF_WMMA2=1`, `STRATA_SIDE_MIXER=2`, `STRATA_GR_UP75=1`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_GU_SWIGLU=1`, `STRATA_QSA_ROWS=1`, `STRATA_ATTN_DAILY=1`, `STRATA_GR_NORM_FAST=1`, `STRATA_ARGMAX_ROWS_SM70=1`, `STRATA_QIL=1`, `STRATA_EXPDEC=1`, `STRATA_GR_DOWN_TG=1`). На 2×V100 даёт **+11.4% decode** (74.6 → 83.1 tok/s).
- **Interleaved Small-Batch MMVQ (`STRATA_QIL=1`, `STRATA_MMVQ_IL*`, `STRATA_B6_MMVQ_ROWS=1`)** — `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/q8_1_il.cuh`:
  - Для verify-окон `T=2..8` переупаковывает `q8_1`-активации с чередованием (`int2`/`int4` за одну загрузку), снижая давление на L1/tex-кэш и читая веса один раз на всё окно.
- **Expert Mode 8 & Shared-Memory Codebook (`STRATA_EXP_MODE=8`, `STRATA_EXPDEC=1`, `STRATA_TQ_SUB8=1`)** — `src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/s2_expert_grouped.cu`, `src/kernels/cuda/tq_lut_i8.cuh`:
  - Кэширует кодбук и активации в shared memory и применяет знаки до `dp4a`, убирая узкое место битовой распаковки на V100.
- **Wide Vector-Store Dequantization (`STRATA_DEQUANT_WIDE=1`)** — `src/kernels/cuda/iq_kernels.cu`, `dequant_s2.cu`, `dequant_bf16.cu`:
  - Векторные записи при деквантизации нативных весов (битово-эквивалентно).

### 1.2. Слитые ядра и эпилоги (Fused Kernels)
- **Fused Gate/Up + SwiGLU + `q8_1` (`STRATA_GU_SWIGLU=1`)** — `src/kernels/cuda/iq_kernels.cu`:
  - Объединяет gate/up проекции MoE, SwiGLU и квантование в `q8_1` в один запуск, экономя HBM-трафик и launch overhead.
- **Fused Hyper-Connections (GR) (`--no-fused-gr`, `STRATA_GR_UP75=1`, `STRATA_GR_NORM_FAST=1`, `STRATA_GR_DOWN_TG=1`, `STRATA_HC_V100=1`)** — `src/kernels/cuda/fused_gr.cu`:
  - Сливает 6 ядер чтения 4-поточного residual stack в 160 персистентных блоков (2 блока/SM на 80-SM V100) и K-split чтение down-матрицы раз на всё verify-окно.
- **Fused GDN Step + Output Norm (`--no-fused-gdn`, `STRATA_FUSE_CONVAB`, `STRATA_SIDE_MIXER=2`)** — `src/kernels/cuda/fused_gdn.cu`:
  - Объединяет рекуррентный шаг GDN (36 слоёв) с выходной RMS-нормой.
- **Fused Combine / Hits / Head / Multi-Row Argmax (`STRATA_FUSE_HITS`, `STRATA_FUSE_HEAD_GR`, `STRATA_ARGMAX_ROWS_SM70=1`, `STRATA_COMMIT_BATCH=1`)** — `src/kernels/cuda/verify_kernels.cu`, `sampler.cu`.

### 1.3. CUDA Graphs & Zero-Sync Device Plan
- **Full-Layer Token & Verify-Window CUDA Graphs (`--no-capture`, `--no-token-graph`, `STRATA_VERIFY_ASYNC_LAUNCH`, `STRATA_VERIFY_ALL_RESIDENT`)** — `src/core/graph.cpp`, `src/core/layer.cpp`, `src/core/verify.cpp`:
  - Захватывает **целый слой** (GDN + QSA + MoE + norm + `lm_head` + commit) в CUDA Graph. Позиции/длины передаются через device-буферы, а mid-graph сигнализация CPU (роутер) идёт через mapped pinned memory без разрыва графа.
- **On-Device Routing Plan (`STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_DOORBELL_STORE`, `STRATA_FUSE_WAIT`)** — `src/core/verify.cpp`, `verify_kernels.cu`:
  - Для слоёв с 100% резидентностью строит план на GPU, убирая host round-trip (~2.5 ms/окно на V100, **-5.1% ms/tok**).

### 1.4. Expert Cache (VRAM), Адаптивный уровень и Routing-оптимизации
- **Global Shared Profiled Expert Cache (`--expert-cache N|auto`, `--expert-profile PATH`, `--vram-elastic`)** — `src/core/expert_cache.cpp`, `src/core/vmm.cpp`:
  - Единый глобальный пул слотов на все слои GPU, предзагружаемый по профилю `profile.bin`.
- **Adaptive Swaps + Overlap/Lag (`--adapt-every`, `--adapt-swaps`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_LAG=2`)** — `src/core/expert_cache.cpp`, `verify.cpp`:
  - Перекрывает H2D-свопы горячих экспертов со следующим verify-окном (**+6..10%** на PCIe-картах).
- **Routing Approximations (`STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_VERIFY_ECAP=N`, `STRATA_ROUTE_RESIDENT`)** — `src/kernels/cuda/router_top10.cu`:
  - Опциональный пропуск промахнувшихся хвостовых экспертов ранга >=7 (**+13–15% decode**, меняет выходы).

### 1.5. PCIe Async DMA, CPU Expert Pool (AVX1/AVX2/AVX-512) и Dual-Socket NUMA
- **Hybrid PCIe Miss Offload (`--pcie-frac F`, `--pcie-mode dma|direct|kernel`, `STRATA_DMA_BATCH`)** — `src/core/verify.cpp`, `expert_source.cpp`:
  - Делит промахи между PCIe DMA (по отдельному stream, **+8.1% tok/s** на 2×V100) и CPU-пулом.
- **Multi-ISA CPU Kernels (`AVX1` / `F16C` / `AVX2` / `AVX-VNNI` / `AVX-512`)** — `src/kernels/cpu/*_avx1.cpp`, `*_avx2.cpp`, `*_avx512.cpp`:
  - Полноценный SIMD-стек без падения в скаляр на AVX1 Xeon E5 v1/v2 и с полным 512-bit/VNNI ускорением на Xeon Scalable.
- **Dual-Socket NUMA (`STRATA_NUMA_POLICY=auto|isolate|sharded|mirror`, `STRATA_NUMA_EXPERTS`, `--kv-numa-node`, `--ple-numa-node`, `--conversation-cache-numa-node`)** — `src/kernels/cpu/numa.cpp`, `pool.cpp`:
  - `mbind(MPOL_BIND)`, локальные DRAM-зеркала (`mirror`) и привязка воркеров к физическим ядрам без cross-socket QPI/UPI трафика.

### 1.6. Speculative Decoding, QSA/KV и Multi-GPU
- **MTP + Suffix Drafter + Cost-Based `DraftPolicy` + DFlash2 (`--mtp`, `--spec`, `--spec-min-p`, `--suffix-draft`, `--dflash2`, `--coupled-draft`)** — `src/core/mtp.cpp`, `src/spec/draft_policy.cpp`, `src/core/dflash2.cu`:
  - `DraftPolicy` по EMA-стоимости окон `T=1..8` динамически выбирает оптимальную глубину и источник драфта.
- **QSA Decode & Compact Top-K (`STRATA_ATTN_PRE75=1`, `STRATA_ATTN_DAILY=1`, `STRATA_QSA_ROWS=1`, `STRATA_TOPK_COMPACT=1`)** — `src/kernels/cuda/qsa_decode_attn.cu`, `qsa_select.cu`.
- **KV Cache Quantization & VMM (`--kv fp16|int8|q4_0|k8v4|tq3..tq8`, `STRATA_KV_ROT`, `--kv-grow`, `--kv-resident`)** — `src/kernels/cuda/kv_q8.cu`, `kv_q4.cu` (Walsh-Hadamard), `kv_tq.cu` (TurboQuant).
- **Continuous Batching & Layer-Split (`--batch`, `--batch-groups`, `--layer-split`, `--pipeline-windows 2`, `--peer-device`)** — `src/program/generate.cpp`.

---

## 2. Фичи ускорения Prefill в Qwen4

### 2.1. Заимствование Expert Cache и VRAM/Host планирование
- **Auto Chunking & Expert-Cache Borrowing (`--prefill CHUNK|auto[:N]`, `STRATA_PREFILL_LEND_PCT`, `STRATA_PREFILL_LOAN_EXACT=1`, `STRATA_PF_HC_REGION=1`, `STRATA_PF_GROUP_SCRATCH=1`)** — `src/prefill/prefill.cpp`, `src/prefill/vram_plan.cpp`:
  - Временно одалживает хвост глобального кэша экспертов под буферы префилла (до 8192/16384/32768 токенов), с оверлеем взаимоисключающих регионов (`m.region`) и точным расчётом займа (`LOAN_EXACT` даёт **+13.3%** на 6K промпте).
- **Balanced Chunking, Overlap Refill & Post-Prefill Promotion (`STRATA_PREFILL_EQUAL`, `STRATA_PREFILL_REFILL_OVERLAP`, `STRATA_PREFILL_PROMOTE=2048`)** — `src/prefill/prefill.cpp`:
  - Выравнивает размер чанков, перекрывает refill на multi-GPU и сразу продвигает горячие эксперты промпта в стабильные слоты (TTFT: 1176.9 → 987.3 ms).

### 2.2. Volta FP16 Tensor-Core Prefill (`sm_70`) и MMQ
- **FP16 WMMA Grouped MoE (`STRATA_PF_WMMA=1`, `STRATA_PF_WMMA2=1`, `STRATA_PF_WMMA_LEAN=1`, `STRATA_PF_WMMA_SKINNY=1`)** — `src/prefill/moe_fp16tc.cu`:
  - 8 warps, тайл 64×128×64, деквантизация в SMEM + `wmma::mma_sync` `m16n16k16` FP16→FP32 (**+8.6%..+19.7%** на 2×V100); `WMMA_LEAN` экономит ~420 MB буферов, `WMMA_SKINNY` ускоряет бакеты ≤8 строк на 35–45%.
- **Direct Resident MMQ (`STRATA_MMQ_DIRECT=1`, `STRATA_MMQ_KQ=1`, `STRATA_PF_FUSED`)** — `src/prefill/moe_mmq.cu`, `moe_fused.cu`:
  - Читает резидентные эксперты прямо из слотов без gather-копий.

### 2.3. Глубокое PCIe-кольцо, Issuer-поток и гибридный CPU-split
- **Pipelined H2D Streaming Ring (`STRATA_PREFILL_RING`, `STRATA_PREFILL_STREAM_AHEAD=1`, `STRATA_PREFILL_ISSUER=1`, `STRATA_STAGER_RING`)** — `src/prefill/prefill.cpp`:
  - Отдельный issuer-поток заранее стримит холодные эксперты **следующего слоя** по copy-stream во время вычисления attention/dense текущего слоя.
- **CPU-Assisted Short-Chunk Prefill (`STRATA_PREFILL_CPU_SHARE=auto`, `STRATA_PREFILL_STREAM_MIN`)** — `src/prefill/prefill.cpp`:
  - Автоматически делит холодные эксперты между 2×CPU и PCIe GPU (**-26..35%** времени на коротких/средних промптах).

### 2.4. Миксеры и кэширование контекста
- **Chunked WY GDN Recurrence (`STRATA_GDN_CHUNK`, `STRATA_GDN_REC_FAST`, `STRATA_GDN_CONVL2`)** — `src/prefill/gdn_chunk.cu`.
- **Volta `mma.m8n8k4` Prompt Attention (`prompt_attn_v70_kernel`, `STRATA_PA_V70_PREFETCH=1`) & `STRATA_SELECT_SIMT=1`** — `src/kernels/cuda/qsa_prompt_attn.cu`, `qsa_select.cu` (**+15..18%** prefill на V100 + **+5..12%** на 65K–131K селекции).
- **3-Tier Prefix & Conversation Cache (RAM + Disk) + Deferred Anchor (`STRATA_INPUT_ANCHOR_DEFER=1`, `STRATA_CKPT_POOL=1`)** — `src/core/conversation_*.cpp`.

---

## 3. Сравнение ядер: Qwen4 vs `ncx` vs `strata-nemochonk`

| Подсистема | Qwen4 (основной движок) | `ncx` (`.strata` pack) | `strata-nemochonk` (GGUF / ST) |
|---|---|---|---|
| **Dense/Trunk Decode (`T=1..8`)** | Interleaved `q8_1` (`STRATA_QIL`), `SM70_TABLE`, `fused_gr` (160 блоков), `ARGMAX_ROWS_SM70` | `trunk_dp` DP4A, `use_wstep` (слияние `wide_write` + `wide_read`) | `k_kquant_gemv` DP4A (`M=1..8`, **без interleave**), `nc_trunk_fused.inc` **не подключён**, fused Q8_1 только при `T=1` |
| **MoE Prefill (`sm_70` WMMA)** | FP16 WMMA 64×128×64 для всех IQ/K-quants (`moe_fp16tc.cu`), `WMMA_LEAN`, `WMMA_SKINNY` | FP16 WMMA 64×32×128 (`ncx_oldtc_experts.cuh`) + GPU counting sort | WMMA 16×32×32 **только для `Q8_0` и `MXFP4`**; для `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K` — **нет WMMA** (падает в DP4A `<=8` ток/группу) |
| **Prefill Pipeline & PCIe Ring** | Кольцо до 384–1024 слотов, issuer-поток, **перекрытие H2D следующего слоя**, `CPU_SHARE=auto` | **Layer-major super-batch (`pp_super_T`)**, zero-host-sync static `ExpDesc` | 2-буферный ping-pong внутри слоя, **нет layer-major**, нет предзагрузки след. слоя; `enable_cold_stage` на Gen3+AVX2 >12 thr **выкл. по умолчанию** |
| **Prefill Expert Borrow** | Хвост **глобального** пула (`plan_lend_chunks`, равномерно самые холодные слоты) | Хвост **глобального** пула (`tier.nhot`) | Хвост **послойной** арены (вытесняет **последние слои целиком в 0 слотов**) |
| **Recurrent Mixer (GDN / GDP)** | `fused_gdn` (`T=1`), `gdn_chunk.cu` (WY 64-tok), `GDN_REC_FAST` | `ncx_gdp_prefill.cuh`: **in-place strided conv1d** + Gram-coupled `gdp_scan_prompt` (0 cuBLAS SGEMM) | `nc_gdp_t1_fused` (`T=1`), отдельный `nc_split_6_bf16` + 6 буферов + FP32 WY через cuBLAS SGEMM (`T>=2048`) |
| **Sparse Attention (QSA / DSA)** | `prompt_attn_v70` (`mma.m8n8k4` + prefetch), `TOPK_COMPACT` (1-проходный), WHT Q4_0 KV + TQ | `ncx_dsa_prefill.cuh`: `k_topk_det_fast` (float4 + SMEM cache), whole-row MQA | `k_mqa_attn_wmma_f16` (BF16/Q8_0, **нет WMMA для Q4_0 KV**), 4-ядерный hist11 только при `T=1`, Q4_0 KV без WHT |
| **CPU Experts & NUMA** | AVX1 + F16C + AVX2 + **AVX-512 + VNNI**, NUMA `isolate`/`sharded`/`mirror` | AVX1 + AVX2 + `avx2q` + **AVX-512 + VNNI**, dynamic row-split, NUMA `mirror` | AVX1 + AVX2 (**нет AVX-512 / VNNI**), NUMA `isolate`/`sharded`/`mirror` есть |
| **CUDA Graph Capture** | **Полный слой** (GDN + QSA + MoE + `lm_head` + commit), device-side pos, pinned doorbell | Целые цепочки слоёв **включая MoE** (в `FULL`/`direct_pin`) | **Только pre-dispatch GDP-блоков** (обрывается на MoE, DSA и `lm_head`) |
| **Speculative Decoding** | MTP + Suffix + **cost-based `DraftPolicy`** + DFlash2 + `ADAPT_OVERLAP`/`NOWAIT` | `Spec2` (cost-based) + **DMTP-5** + compact `gdp_commit` (-150..217 MiB VRAM) | MTP + Suffix (без cost-based `DraftPolicy`, полный `ssm_hist[4]` ~150–200 MiB VRAM) |
| **Expert Cache** | **Глобальный пул**, VMM segments, `AdaptGate` + `ADAPT_OVERLAP` | **Глобальный пул**, `NCX_LAYER_WEIGHT`, `tier.direct_pin` | **Послойные равномерные слоты**, `AdaptGate`, async `PROMO_RING=8`, VMM `--elastic` |

---

## 4. Какие фичи можно добавить в `strata-nemochonk` (приоритетный Roadmap для V100 + 2×CPU)

Отсортировано по соотношению **прирост производительности / сложность реализации**:

| # | Фича | Статус | Источник | Что улучшит | Сложность | Ожидаемый прирост (V100 + 2×CPU) |
|---:|---|---|---|---|---|---|
| **1** | **Глобальный общий пул экспертов + равномерное вытеснение хвоста при `--prefill auto:N`** (+ `STRATA_LAYER_WEIGHT` / `NCX_LAYER_WEIGHT`) | **Реализовано** (`01f3e1758`) | `ncx` / Qwen4 | Убирает обнуление последних MoE-слоёв при prefill-займе; отдаёт больше слотов слоям с «горячим» распределением | Medium | **Prefill +10–25%** (при `--prefill auto`), **Decode +5–15%** hit-rate |
| **2** | **FP16 WMMA Grouped MoE Prefill для всех K-quants (`Q4_K`..`Q6_K`, `Q3_K`, `Q2_K`)** | **Реализовано** (`01f3e1758`) | `ncx_oldtc_experts.cuh` / `moe_fp16tc.cu` | Задействует 112 TFLOPS FP16 TC на V100 вместо DP4A `<=8` ток/группу на популярных K-quant GGUF | Medium | **Prefill +1.8×–3.5×** на K-quant GGUF (`Q4_K_M`, `Q5_K`, `Q6_K`) |
| **3** | **Расширение CUDA Graph на DSA + `lm_head` / `argmax`** (device-side `d_cur_pos` + 1024-tok KV buckets) | **Реализовано** (`910d76358`) | Qwen4 `layer.cpp` / `ncx` | Убирает десятки неграфованных запусков на каждом decode/verify шаге | Medium | **Decode +8–18%** (особенно при высоком hit-rate и `T=1..4`) |
| **4** | **Interleaved `q8_1` (`Q81Il`) для `T=2..8` + подключение `nc_trunk_fused.inc` + `use_wstep` + `float4` Volta `argmax`** | **Реализовано** (`910d76358`) | Qwen4 `q8_1_il.cuh` / `ncx` | Убирает `M` раздельных чтений активаций при verify и лишние проходы `wide_write`+`wide_read` по HBM | Easy–Medium | **Decode verify (`T=2..8`) +10–18%**, `T=1` **+3–6%** |
| **5** | **Milestone 3 GDP Prefill (`nc_gdp_prefill_inplace_fused`) + Fast Deterministic Top-K (`k_dsa_topk_det_fast` / `STRATA_TOPK_COMPACT`)** | **Реализовано** (`6223be962`) | `ncx` / Qwen4 `qsa_select.cu` | Убирает `nc_split_6_bf16`, 6 буферов GDP и cuBLAS SGEMM WY; 1-проходный Top-K на длинном контексте | Easy–Medium | **Prefill +5–15%** + экономия VRAM (больше чанк/кэш) |
| **6** | **Cost-based `DraftPolicy` + компактный `STRATA_GDP_HIST_SLOTS` + `STRATA_ADAPT_NOWAIT`/`LAG`** | **Реализовано** (`6223be962`) | Qwen4 `draft_policy.cpp` / `ncx_spec2.inc` | Адаптивный выбор глубины verify под реальную цену CPU-промахов + экономия VRAM | Easy | **Decode +5–12%** + экономия VRAM под эксперты |
| **7** | **Layer-Major Super-Batch Prefill (`pp_super_T`) + глубокое PCIe-кольцо с перекрытием слоёв + `CPU_SHARE=auto`** | В плане | `ncx` / Qwen4 `prefill.cpp` | В `S` раз меньше перекачек холодных экспертов на длинных промптах (> чанка) + 100% загрузка PCIe и 2×CPU | Hard | **Prefill +30–80%** на длинных промптах (`>= 4K–64K`) |
| **8** | **AVX-512 + AVX-512 VNNI ядра в `nc_cpu_mxfp4`** | В плане | `ncx_cpu_expert_avx512*.cpp` | Полная ширина 512-bit + `vpdpbusd` на Xeon Scalable (не актуально для AVX1-only Xeon v1/v2, но критично на Skylake-SP+) | Easy–Medium | **Decode/Prefill CPU-ветки +25–60%** (на AVX-512 CPU) |
| **9** | **Q4_0 KV с Walsh-Hadamard ротацией + FP16 WMMA TC для Q4_0 MQA** | В плане | Qwen4 `kv_q4.cu` | Улучшает качество Q4_0 KV и включает Tensor Cores для Q4_0 attention | Easy–Medium | **Prefill +15–30%** на DSA при `--kv q4_0` + лучше точность |
| **10** | **`STRATA_PREFILL_PROMOTE` (пост-префилл промоушен горячих экспертов промпта при `pp_borrow_end`)** | **Реализовано** (`6223be962`) | Qwen4 `prefill.cpp` | При возврате займа сразу кладёт горячие эксперты промпта в слоты, ускоряя первые ходы декода | Easy | **-10–15% TTFT** на многошаговых агентных сессиях |

---

### Быстрые победы именно для текущего стенда (V100 32GB + 2×CPU AVX1 + `UD-Q8_K_XL`)

На текущей модели `UD-Q8_K_XL` (где `Q8_0` WMMA уже есть, а CPU — AVX1) наибольшую отдачу дадут:
1. **#1 Глобальный пул экспертов** — чтобы `--prefill auto:16384` не сносил последние слои в 0 слотов и повысил hit-rate декода.
2. **#7 Layer-Major Super-Batch (`pp_super_T`) + перекрытие H2D следующего слоя** — главный резерв ускорения длинного префилла (32K–64K токенов) при 57% холодных экспертов.
3. **#3 Расширение CUDA Graph (DSA + MoE + `lm_head`) + #4 Interleaved `q8_1` + `use_wstep`** — главный резерв ускорения декода и MTP-верификации (`T=1..4`).
4. **#5 `ncx_gdp_prefill.cuh` + `k_topk_det_fast`** — ускорение префилла и экономия VRAM без риска для точности.

---

## 5. Обновления из `feat/v100-q8-sync` (синхронизация Q8 + Tesla V100 32GB)

Дополнительно синхронизированы и адаптированы под **Q8-кванты на Tesla V100 32GB (`sm_70`)** следующие фичи и исправления из `Niko1221/Strata` (`v0.2.37..v0.2.44`), `jmnargi/Strata-V100` (`feat/nemochonk-v100`, `feat/muse-glimmer-1.5-v100`, `feat/nvlink-v100-p2p`, `perf/volta-gdn-norm`) и `add_features_report_v100`:

### Qwen4 (`strata` / `flash_next`)
- **Гибридное спекулятивное декодирование DFlash2 + MTP + Suffix** (из `add_features_report_v100`: `include/strata/spec/draft_policy.hpp`, `src/spec/draft_policy.cpp`, `src/program/generate.cpp`).
- **2-row MMVQ GEMV для `ncols == 1`** (`src/kernels/cuda/native_mmvq.cu`, идея `f9a049945`): переиспользование загруженного блока активаций `q8_1` на 2 выходные строки при однопоточном декоде `Q8_0` / `Q4_0` / `Q5_0` / `IQ4_NL` на `sm_70` (и остальных архитектурах, кроме `sm_86`/`gfx12` для `Q8_0`; побитово идентично 1-row, отключается `STRATA_NO_MMVQ_ROWS2=1`).
- **Opt-in вытеснение host page-cache для VRAM-резидентных весов** (`STRATA_EVICT_VRAM_PAGE_CACHE=1|auto`, `8aadbbc5f`): коалесцированный `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` после загрузки экспертов в VRAM — освобождает 15–30+ ГБ host page-cache на 188 ГБ Q8_0 Qwen4.
- **Батчевый 2D-grid `kv_append_steps` для FP16 KV** (`744b5d74b`): убирает пошаговые kernel launch в `MtpDrafter::record_front` на FP16 KV (включая streamed host-KV).
- **Opt-in Volta DeltaNet (GDN) output norm** (`STRATA_GDN_NORM_WARP=1`, `c3acd32d7`): 1 warp/head, 4 heads/CTA для ускорения GDN-слоёв prefill на `sm_70`.
- **NVLink P2P prompt helper и split hand-off** (`684fe4449`): `STRATA_PREFILL_HELP_P2P`, `STRATA_SPLIT_P2P` и исправленная двунаправленная P2P-проба для 2×V100.

### NemoChonk (`strata-nemochonk` и `ncx`)
- **Динамическое число CPU-воркеров prefill vs decode** (`179fb2db3`, перенесено и в `ncx_cpu_expert.cpp`, и в `nc_cpu_mxfp4.cpp`): на prefill (`T > 8`) неактивные воркеры сразу засыпают без spin-loop (оставляя ядра под PCIe/CUDA, управляется `NCX_CPU_THREADS_PREFILL` / `NC_CPU_THREADS_PREFILL`), на decode (`T <= 8`) просыпаются все воркеры.
- **Volta 16/32 GB профиль памяти и CPU-оффлоада** (`59c2bc2ed`): `reserve_gib = 0.0625` (64 MiB), dedicated Volta WDDM floor `0.125 GiB`, `grouped_dp4a = 2` на Volta, потолок Windows auto-pinned RAM `34 GiB` на 64 GB+ хостах, slow-link CPU rule (`copy_link_ok` только при H2D ≥ 8 ГБ/с).
- **P07 (`allow_super`) + P13 (CUDA pinned `h_lat`/`h_ycpu`)** из `0cf920432`: в serve-режиме `pp_begin` не вытесняет лишние hot-слоты под неиспользуемые `super_T` / `ExpDesc` буферы; `h_lat`/`h_ycpu` запинены и на CUDA.
- **Opt-in lossless `temp > 0` speculative decoding** (`NCX_SPEC_SAMPLED=1`, `dd7ea3e1a`) через Target Direct Sample в `ncx_serve.inc` / `ncx_spec2.inc`.
- **Критические багфиксы `ncx` / `strata-nemochonk`**: `ev_promo` data-race перед non-decode pool (`9b11e4ba0`), `ev_emb_done` async H2D race (`112694e6c`), проброс зажатого `e.Tmax` (`c7d194d2f`), capture-safe GDP halo pre-alloc + `--port` image routing в `nc_http_server.hpp` (`6a962e303`), фикс Windows `wait_backoff()` (`28e603d6e`).
