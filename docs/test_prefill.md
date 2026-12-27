# Методика тестирования скорости префилла `strata-nemochonk` (Tesla V100 32GB + 2×CPU NUMA Mirror)

## Цель

Подобрать оптимальную комбинацию параметров префилла для модели **`NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL`** на связке **Tesla V100-PCIE-32GB (`sm_70`) + 2-сокетный CPU (AVX1, `--numa-policy mirror`)**, максимизирующую:
1. **`pp (tok/s)`** на коротких (`2048`), средних (`8192`) и длинных (`32768`) промптах.
2. **Реальный TTFT в `--serve`** (включая время восстановления вытесненного хвоста экспертного кэша `[nc] prefill borrow end: restored ... in X ms`).
3. **`tg (tok/s)` и `VRAM Hit%`** (без деградации скорости декода после префилла).

---

## Базовые параметры стенда

```bash
ENGINE=/opt/strata/engine-cuda12/strata-nemochonk
MODEL=/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
BASE_ARGS="--model $MODEL --ctx 65536 --kv q8_0 --elastic 0 --vram-reserve-gb 1.0 --overlap 1 --numa-policy mirror --expert-profile auto"
BENCH_ARGS="--bench --pp 2048,8192,32768 --tg 64 --repeats 2"
```

> **Важно:** перед замерами убедитесь, что в логе запуска есть:
> - `NUMA experts: mode=mirror ... mbind=ok`
> - при `--prefill auto:N` во время префилла выводится `[nc] prefill borrow: chunk=...` и `[nc] prefill borrow end: restored ...`.

---

## Этапы тестирования (по убыванию влияния)

### Этап 1. Размер чанка и заимствование экспертного кэша (`--prefill N` vs `--prefill auto:N`)

Фиксируем `--cpu-threads 21` и сравниваем owned-чанки с borrowed-чанками:

| Тест | Флаг | Ожидаемый эффект |
|---|---|---|
| 1.1 | `--prefill 1024` | Базовый owned-режим (без вытеснения экспертов) |
| 1.2 | `--prefill 2048` | Крупнее owned-чанк, меньше VRAM под горячие эксперты |
| 1.3 | `--prefill auto:2048` | Компактный owned (`256`), заём до `2048` |
| 1.4 | `--prefill auto:4096` | Компактный owned (`256`), заём до `4096` |
| 1.5 | `--prefill auto:8192` | Компактный owned (`256`), заём до `8192` |
| 1.6 | `--prefill auto:16384` | Компактный owned (`256`), заём до `16384` |
| 1.7 | `--prefill auto:32768` | Максимальный заём (проверка баланса вытеснения/refill) |

```bash
for mode in "--prefill 1024" "--prefill 2048" "--prefill auto:2048" "--prefill auto:4096" "--prefill auto:8192" "--prefill auto:16384" "--prefill auto:32768"; do
  echo "=== STAGE 1: $mode ==="
  $ENGINE $BASE_ARGS --cpu-threads 21 $mode $BENCH_ARGS
done
```

Зафиксировать лучший вариант как `BEST_PREFILL` (например, `--prefill auto:8192`).

---

### Этап 2. Гибридный split холодных экспертов между 2×CPU и PCIe GPU

На `BEST_PREFILL` подбираем баланс между PCIe-стримингом крупных бакетов на V100 и вычислением мелких бакетов на 2×CPU (NUMA mirror):

| Тест | Переменные окружения | Режим |
|---|---|---|
| 2.1 | `STRATA_PCIE_COLD_PREFILL=0` | 100% холодных экспертов на 2×CPU |
| 2.2 | `STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=0` | 100% холодных экспертов по PCIe на GPU |
| 2.3 | `STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=20` | Гибрид: 20% CPU / 80% PCIe (дефолт) |
| 2.4 | `STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=40` | Гибрид: 40% CPU / 60% PCIe |
| 2.5 | `STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=60` | Гибрид: 60% CPU / 40% PCIe |
| 2.6 | `STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=80` | Гибрид: 80% CPU / 20% PCIe |

```bash
BEST_PREFILL="--prefill auto:8192"  # заменить на победителя Этапа 1

echo "=== STAGE 2: CPU-only cold ==="
STRATA_PCIE_COLD_PREFILL=0 $ENGINE $BASE_ARGS --cpu-threads 21 $BEST_PREFILL $BENCH_ARGS

for pct in 0 20 40 60 80; do
  echo "=== STAGE 2: PCIe+CPU split (CPU=${pct}%) ==="
  STRATA_PCIE_COLD_PREFILL=1 STRATA_PCIE_COLD_CPU_PCT=$pct \
    $ENGINE $BASE_ARGS --cpu-threads 21 $BEST_PREFILL $BENCH_ARGS
done
```

Зафиксировать лучший режим как `BEST_COLD_ENV`.

---

### Этап 3. Q8_0 MoE Tensor Cores (WMMA) vs DP4A на Volta (`sm_70`)

На `BEST_PREFILL` + `BEST_COLD_ENV` сравнить:

```bash
for tc in 1 0; do
  echo "=== STAGE 3: STRATA_Q8_MOE_TC=$tc ==="
  eval "$BEST_COLD_ENV STRATA_Q8_MOE_TC=$tc $ENGINE $BASE_ARGS --cpu-threads 21 $BEST_PREFILL $BENCH_ARGS"
done
```

---

### Этап 4. Число CPU-потоков (`--cpu-threads`)

На 2-сокетной системе (24 логических потока) проверить физические ядра vs HT и запас потоков под GPU/PCIe:

```bash
for thr in 12 16 18 20 21 22 24; do
  echo "=== STAGE 4: --cpu-threads $thr ==="
  eval "$BEST_COLD_ENV $ENGINE $BASE_ARGS --cpu-threads $thr $BEST_PREFILL $BENCH_ARGS"
done
```

---

### Этап 5. Кэш FP16 dense-весов (`STRATA_NC_FP16_DENSE_CACHE_MIB`)

Проверить, окупается ли кэширование деквантованных dense-матриц на длинных промптах (ценой уменьшения слотов экспертов в VRAM):

```bash
for mib in 0 1024 2048; do
  echo "=== STAGE 5: STRATA_NC_FP16_DENSE_CACHE_MIB=$mib ==="
  eval "$BEST_COLD_ENV STRATA_NC_FP16_DENSE_CACHE_MIB=$mib $ENGINE $BASE_ARGS --cpu-threads $BEST_THR $BEST_PREFILL $BENCH_ARGS"
done
```

---

### Этап 6. Контрольный замер в `--serve` на реальном промпте (~42K токенов)

После выбора лучшей конфигурации из Этапов 1–5 прогнать 2 реальных запроса через `serve/server.py` (холодный префилл 42K + повторный запрос с prefix/conversation cache) и проверить в логе движка:
1. Фактический `chunk` в `[nc] prefill borrow: chunk=... (evicted X/Y slots)`.
2. Время восстановления слотов `[nc] prefill borrow end: restored X expert slots (... in Y ms)`.
3. Реальный **TTFT** и скорость генерации **`tg (tok/s)`** + **`expert cache hit%`**.

---

## Шаблон таблицы результатов

| Конфигурация | pp2048 (tok/s) | pp8192 (tok/s) | pp32768 (tok/s) | Refill (ms) | tg64 (tok/s) | VRAM Hit% | Примечания |
|---|---:|---:|---:|---:|---:|---:|---|
| `--prefill 1024` (baseline) | | | | 0 | | | |
| `--prefill 2048` | | | | 0 | | | |
| `--prefill auto:4096` | | | | | | | |
| `--prefill auto:8192` | | | | | | | |
| `--prefill auto:16384` | | | | | | | |
| `--prefill auto:32768` | | | | | | | |
| `BEST + CPU_PCT=0` | | | | | | | |
| `BEST + CPU_PCT=40` | | | | | | | |
| `BEST + CPU_PCT=60` | | | | | | | |
| `BEST + CPU_PCT=80` | | | | | | | |
| `BEST + Q8_MOE_TC=0` | | | | | | | |
| `BEST + --cpu-threads N` | | | | | | | |
| `BEST + FP16_DENSE_CACHE` | | | | | | | |
