# Методика поиска минимального `--vram-reserve-gb` без OOM (`strata-nemochonk`, Tesla V100 32GB)

## Цель

Найти минимально безопасное значение `--vram-reserve-gb` для боевой конфигурации **`NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL`** на **Tesla V100-PCIE-32GB (`sm_70`)**, при котором:
- выделяется максимум слотов горячих экспертов в VRAM;
- отсутствуют OOM (`cudaErrorMemoryAllocation`) и тихие откаты CUDA-графов;
- стабильно работают `--prefill auto:N`, `--cuda-graph 1`, `--mtp 1`, `--lookup 3`, `--conversation-cache-mib` и сэмплинг при `temp > 0`.

---

## Что аллоцирует VRAM после загрузки модели (`load()`)

| Источник | Когда срабатывает | Типичный объём |
|---|---|---|
| Захват CUDA-графов (`--cuda-graph 1`) | Первые шаги декода `T=1` и MTP/lookup verify `T=2..6` | ~100–300 MiB (драйверные пулы графов) |
| Ленивые cuBLAS workspace | Первый GEMM каждой размерности (`chunk=16384`, `T=1..4`, `lm_head`) | ~32–128 MiB |
| MTP rollback descriptors (`d_rb_desc`) | Первый отклонённый спекулятивный токен | < 1 MiB |
| Conversation cache (`ensure_conv_stage`) | Первый `park` / `unpark` (`2 × 32 MiB` pinned + events) | служебные структуры драйвера |
| Vision (`--vision-mode gpu`) | Первое изображение максимального разрешения | 0 Б при `--vision-mode cpu` |

---

## Сетка значений (бинарный поиск сверху вниз)

1. Базовый ориентир: **`1.00`** GiB (фиксируем эталонные `tg tok/s`, `VRAM Hit%`, `experts=X/512`).
2. Основной проход: **`0.50` → `0.25` → `0.15` → `0.10` → `0.05`** GiB.
3. Уточнение границы: шаг **`0.025–0.05` GiB** между последним зелёным и первым упавшим значением.

---

## Стресс-профиль (5 обязательных сценариев на каждом значении)

Тест прогоняется через `strata-nemochonk --serve` (или через HTTP API `serve/server.py`) с боевыми флагами:

1. **Сценарий 1 — Длинный холодный префилл + заимствование кэша + `temp=1.0`:**
   - Промпт A: **42 000 токенов**, `max_new=256`, `temperature=1.0 top_p=0.95`.
   - Триггерит: `pp_borrow_begin` → cuBLAS workspaces на крупном чанке → `pp_borrow_end` (refill) → захват CUDA-графов `T=1..4` → MTP-откаты (`d_rb_desc`) → GPU-сэмплинг.
2. **Сценарий 2 — Продолжение A в greedy-режиме (`temp=0`) + suffix-lookup:**
   - Промпт A + 512 новых токенов, `max_new=256`, `temperature=0`.
   - Триггерит: быстрый `reuse_prefix`, suffix-lookup verify (`T=2..6`) и дополнительные CUDA-графы.
3. **Сценарий 3 — Conversation cache `park` (D2H) + `unpark` (H2D):**
   - Промпт B (другой диалог, **42 000 токенов**), `max_new=128`, `temperature=1.0` → паркует A (`ensure_conv_stage` + D2H).
   - Возврат к промпту A + 1024 токена, `max_new=128`, `temperature=1.0` → паркует B и восстанавливает A (H2D).
4. **Сценарий 4 — Высокий контекст (DSA Top-2048 при большом `kv_len`):**
   - Промпт C: **128 000–200 000 токенов** (в пределах `--ctx 262144`), `max_new=64`, `temperature=1.0`.
5. **Сценарий 5 — Vision *(только при `--vision-mode gpu`)*:**
   - Изображение максимального разрешения (`1536×1536`). При `--vision-mode cpu` не требуется (0 Б VRAM).

---

## Готовый скрипт прогона (через `--serve` stdin/stdout + `nvidia-smi`)

Сохраните как `run_vram_reserve_test.sh` и запустите на хосте с V100:

```bash
#!/usr/bin/env bash
set -euo pipefail

ENGINE="${ENGINE:-/opt/strata/engine-cuda12/strata-nemochonk}"
MODEL="${MODEL:-/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}"
MTP="${MTP:-/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
MMPROJ="${MMPROJ:-/models/mmproj-BF16.gguf}"
RESERVES="${RESERVES:-1.00 0.50 0.25 0.15 0.10 0.05}"
OUTDIR="${OUTDIR:-/tmp/vram_reserve_tests}"
mkdir -p "$OUTDIR"

# Генерируем входной скрипт для --serve (сценарии 1..4)
PAYLOAD="$OUTDIR/serve_payload.txt"
python3 - <<'PY' > "$PAYLOAD"
def seq(start, n):
    # Детерминированные валидные ID токенов (избегаем спецтокенов 0..100)
    return ",".join(str(1000 + ((start + i * 7) % 50000)) for i in range(n))

A_42k = seq(1, 42000)
A_plus_512 = A_42k + "," + seq(500000, 512)
B_42k = seq(900000, 42000)
A_plus_1k = A_plus_512 + "," + seq(1200000, 1024)
C_128k = seq(2000000, 128000)

# 1. Холодный префилл 42K + borrow + temp=1.0 + MTP/CUDA-graphs
print(f"GEN 256 temperature=1.0 top_p=0.95 min_p=0.005 seed=42 {A_42k}")
# 2. Продолжение A greedy (lookup verify + дополнительные графы)
print(f"GEN 256 temperature=0 seed=42 {A_plus_512}")
# 3. Другой диалог B 42K (park A -> ensure_conv_stage + D2H)
print(f"GEN 128 temperature=1.0 top_p=0.95 min_p=0.005 seed=43 {B_42k}")
# 4. Возврат к A (park B + unpark A H2D)
print(f"GEN 128 temperature=1.0 top_p=0.95 min_p=0.005 seed=44 {A_plus_1k}")
# 5. Длинный контекст 128K
print(f"GEN 64 temperature=1.0 top_p=0.95 min_p=0.005 seed=45 {C_128k}")
print("QUIT")
PY

for res in $RESERVES; do
  LOG="$OUTDIR/reserve_${res}.stderr.log"
  OUT="$OUTDIR/reserve_${res}.stdout.log"
  CSV="$OUTDIR/reserve_${res}.vram.csv"
  echo "============================================================"
  echo "Testing --vram-reserve-gb $res"
  echo "============================================================"

  nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,nounits -l 1 > "$CSV" &
  SMI_PID=$!

  set +e
  "$ENGINE" --serve \
    --model "$MODEL" \
    --ctx 262144 --prefill auto:16384 --kv q8_0 --elastic 0 \
    --vram-reserve-gb "$res" --promote 6 --overlap 1 --cuda-graph 1 \
    --cpu-threads 21 --numa-policy mirror --lookup 3 \
    --mtp 1 --mtp-gguf "$MTP" --mtp-depth 3 --mtp-adaptive 1 --mtp-sample 1 \
    --mmproj "$MMPROJ" --vision-mode cpu \
    --conversation-cache-mib 15360 --conversation-cache-slots 16 --conversation-cache-min-tokens 1024 \
    --expert-profile auto \
    < "$PAYLOAD" > "$OUT" 2> "$LOG"
  RC=$?
  set -e

  kill "$SMI_PID" 2>/dev/null || true
  wait "$SMI_PID" 2>/dev/null || true

  # Сводка по прогону
  MIN_FREE=$(awk -F',' 'NR>1 {gsub(/ /,"",$3); if (min=="" || $3+0 < min) min=$3+0} END {print min+0}' "$CSV")
  MAX_USED=$(awk -F',' 'NR>1 {gsub(/ /,"",$2); if (max=="" || $2+0 > max) max=$2+0} END {print max+0}' "$CSV")
  EXPERTS=$(grep -m1 "Total VRAM experts:" "$LOG" || true)
  ERRS=$(cat "$LOG" "$OUT" | grep -ciE "out of memory|cudaErrorMemoryAllocation|graph capture|CUDA launch error|^ERR " || true)
  DONES=$(grep -c "^DONE " "$OUT" || true)

  echo "rc=$RC | DONE=$DONES/5 | errs=$ERRS | max_used=${MAX_USED} MiB | min_free=${MIN_FREE} MiB"
  echo "  $EXPERTS"
  grep -E "prefill borrow:|prefill borrow end:|conversation cache: (parked|restored)" "$LOG" | tail -n 10 || true
done
```

---

## Критерии прохождения (Pass / Fail)

Значение `--vram-reserve-gb` считается **PASS**, только если выполнены **все 5 условий**:

1. `rc=0` и `DONE=5/5` (все 5 запросов завершились штатно).
2. `errs=0` — нет `out of memory`, `cudaErrorMemoryAllocation`, `ERR`, ошибок захвата CUDA-графов.
3. Скорость `tg (tok/s)` в строках `DONE` не деградировала относительно эталона `--vram-reserve-gb 1.00` (иначе CUDA-графы тихо откатились в eager-режим).
4. В логе подтверждены `[nc] prefill borrow:`, `[nc] prefill borrow end:` и `[nc] conversation cache: parked / restored`.
5. `min_free` по `nvidia-smi` на пике **> 0 MiB** (для продакшена рекомендуется **>= 150–250 MiB**).

---

## Формула выбора значения для продакшена

$$\text{reserve}_{\text{prod}} = \text{reserve}_{\text{min\_pass}} + 0.15\text{ GiB}$$

Дополнительный запас `+0.15 GiB` (~154 MiB) компенсирует фрагментацию памяти драйвера CUDA при длительном аптайме и редкие пики на нестандартных длинах verify/prefill.

---

## Таблица результатов

| `--vram-reserve-gb` | VRAM experts (слоты / %) | `max_used` (MiB) | `min_free` (MiB) | `DONE` | `errs` | `pp42k` (tok/s) | `tg` (tok/s) | Статус |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1.00` *(эталон)* | | | | /5 | | | | |
| `0.50` | | | | /5 | | | | |
| `0.25` | | | | /5 | | | | |
| `0.15` | | | | /5 | | | | |
| `0.10` | | | | /5 | | | | |
| `0.05` | | | | /5 | | | | |
| *уточнение* | | | | /5 | | | | |
