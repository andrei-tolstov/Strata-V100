# Методика тестирования скорости генерации (`tg tok/s`) `strata-nemochonk` (Tesla V100 32GB + 2×CPU NUMA Mirror)

## Цель

Найти оптимальную комбинацию параметров **декода (`tg tok/s`)** для **`NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL`** на **Tesla V100-PCIE-32GB (`sm_70`) + 2-сокетный CPU (AVX1, `--numa-policy mirror`)**, оценивая:
1. **`tg (tok/s)`** при `temp=0` (greedy) и `temp=1.0` (боевой сэмплинг).
2. **`VRAM Hit%`** и число слотов горячих экспертов в VRAM (`experts=X/512`).
3. **Эффективность спекулятивного декода** (`MTP accept%`, `tok/step`, `lookup accepted`).
4. **Стабильность `tg (tok/s)` на длинном контексте** (`4K`, `32K`, `128K` токенов).

---

## Базовые параметры стенда

```bash
ENGINE=/opt/strata/engine-cuda12/strata-nemochonk
MODEL=/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
MTP=/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

BASE_ARGS="--model $MODEL --ctx 262144 --prefill auto:8192 --kv q8_0 --elastic 0 --vram-reserve-gb 1.0 --overlap 1 --cuda-graph 1 --numa-policy mirror --expert-profile auto"
MTP_ARGS="--mtp 1 --mtp-gguf $MTP --mtp-depth 3 --mtp-adaptive 1 --mtp-sample 1"
BENCH_ARGS="--bench --pp 2048 --tg 256 --repeats 2"
```

> **Совет:** в `--bench` используйте `--tg 256` (не `32` и не `64`), чтобы LRU-промоушен, CUDA-графы и адаптивная глубина MTP успели прогреться и выйти на стационарную скорость.

---

## Этапы тестирования (по убыванию влияния на `tg tok/s`)

### Этап 1. Спекулятивный декод (MTP + Suffix Lookup)

Самый сильный рычаг для `tg tok/s` на V100 (может дать **+1.5×..+2.8×**):

| Тест | Флаги | Что проверяет |
|---|---|---|
| 1.1 | `--mtp 0 --lookup 0` | Чистый baseline декода (`T=1`) |
| 1.2 | `--mtp 1 --mtp-depth 1 --mtp-adaptive 0` | 1-шаговый MTP |
| 1.3 | `--mtp 1 --mtp-depth 2 --mtp-adaptive 0` | 2-шаговый MTP |
| 1.4 | `--mtp 1 --mtp-depth 3 --mtp-adaptive 0` | 3-шаговый MTP (фикс.) |
| 1.5 | `--mtp 1 --mtp-depth 4 --mtp-adaptive 0` | 4-шаговый MTP (фикс.) |
| 1.6 | `--mtp 1 --mtp-depth 3 --mtp-adaptive 1` | Адаптивный MTP до 3 |
| 1.7 | `--mtp 1 --mtp-depth 5 --mtp-adaptive 1` | Адаптивный MTP до 5 |
| 1.8 | `--mtp 1 --mtp-depth 3 --mtp-adaptive 1 --lookup 3 --lookup-max-t 5` | MTP + Suffix Lookup |

```bash
echo "=== STAGE 1.1: Plain decode (no MTP, no lookup) ==="
$ENGINE $BASE_ARGS --cpu-threads 21 --promote 6 --mtp 0 --lookup 0 $BENCH_ARGS

for d in 1 2 3 4; do
  echo "=== STAGE 1: MTP fixed depth=$d ==="
  $ENGINE $BASE_ARGS --cpu-threads 21 --promote 6 --mtp 1 --mtp-gguf "$MTP" --mtp-depth $d --mtp-adaptive 0 --lookup 0 $BENCH_ARGS
done

for d in 3 5; do
  echo "=== STAGE 1: MTP adaptive depth=$d + lookup=3 ==="
  $ENGINE $BASE_ARGS --cpu-threads 21 --promote 6 --mtp 1 --mtp-gguf "$MTP" --mtp-depth $d --mtp-adaptive 1 --lookup 3 --lookup-max-t 5 $BENCH_ARGS
done
```

> **Проверка `temp=1.0`:** дополнительно сравните `--mtp-sample 1` vs `--mtp-sample 0` при `--temp 1.0 --top-p 1.0 --min-p 0.005` на реальном промпте через `--prompt` или `--serve` (`--bench` по умолчанию крутит greedy).

---

### Этап 2. CUDA Graphs и Fused GDP `T=1`

Проверяем реальный выигрыш CUDA-графов и fused-ядра на V100:

```bash
for cg in 1 0; do
  for gdp in 1 0; do
    echo "=== STAGE 2: --cuda-graph $cg, STRATA_GDP_T1_FUSED=$gdp ==="
    STRATA_GDP_T1_FUSED=$gdp $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads 21 --promote 6 --cuda-graph $cg $BENCH_ARGS
  done
done
```

---

### Этап 3. CPU-потоки, NUMA-политика и CPU/GPU Overlap

На декоде промахи в холодные эксперты (57% при 221/512) считаются на 2×CPU — число потоков и NUMA напрямую определяют latency каждого токена:

```bash
for pol in mirror sharded isolate; do
  echo "=== STAGE 3A: --numa-policy $pol ==="
  $ENGINE $BASE_ARGS $MTP_ARGS --numa-policy $pol --cpu-threads 21 --promote 6 $BENCH_ARGS
done

for thr in 12 16 18 20 21 22 24; do
  echo "=== STAGE 3B: --cpu-threads $thr ==="
  $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads $thr --promote 6 $BENCH_ARGS
done

for ov in 1 0; do
  echo "=== STAGE 3C: --overlap $ov ==="
  $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads 21 --promote 6 --overlap $ov $BENCH_ARGS
done
```

---

### Этап 4. Экспертный кэш: LRU-промоушен, `AdaptGate`, профиль и KV-формат

Чем выше `VRAM Hit%`, тем меньше обращений к CPU и выше `tg tok/s`:

```bash
# 4A. Влияние профиля предзагрузки
for prof in auto off; do
  echo "=== STAGE 4A: --expert-profile $prof ==="
  $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads 21 --promote 6 --expert-profile $prof $BENCH_ARGS
done

# 4B. Порог LRU-промоушена и AdaptGate
for pr in 0 2 3 6 10; do
  for ag in 1 0; do
    echo "=== STAGE 4B: --promote $pr, STRATA_NC_ADAPT_PROMOTE=$ag ==="
    STRATA_NC_ADAPT_PROMOTE=$ag $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads 21 --promote $pr $BENCH_ARGS
  done
done

# 4C. Квантование KV-кэша (больше свободного VRAM -> больше горячих экспертов в GPU)
for kv in bf16 q8_0 q4_0; do
  echo "=== STAGE 4C: --kv $kv ==="
  $ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads 21 --promote 6 --kv $kv $BENCH_ARGS
done
```

---

### Этап 5. Деградация `tg (tok/s)` на длинном контексте (`4K` / `32K` / `128K`)

Замеряем скорость генерации на лучшей конфигурации из Этапов 1–4 при разной глубине заполненного KV-кэша:

```bash
$ENGINE $BASE_ARGS $MTP_ARGS --cpu-threads $BEST_THR --promote $BEST_PROMOTE \
  --bench --pp 4096,32768,131072 --tg 256 --repeats 1
```

---

### Этап 6. Контрольный тест в `--serve` (боевой `temp=1.0`, реальный текст/код)

Через `serve/server.py` (или `strata-nemochonk --serve`) прогнать два реальных промпта на **512 генерируемых токенов**:
1. **Кодогенерация / редактирование** (проверяет совместную работу MTP + Suffix Lookup).
2. **Свободное рассуждение (`reasoning_effort=high`, `temp=1.0`)** (проверяет реальный `MTP accept%` при стохастическом сэмплинге `--mtp-sample 1`).

Сравнить в `/v1/status` / `/metrics` (или по полям строки `DONE` в логе): скорость декода (`tok/s` из `made / decode_ms`), `expert_hits / expert_lookups`, `mtp_accepted / mtp_drafted`.

---

## Шаблон таблицы результатов

| Конфигурация | `tg256` @ 2K (tok/s) | `tg256` @ 32K (tok/s) | `tg256` @ 128K (tok/s) | VRAM experts | VRAM Hit% | MTP accept% | Примечания |
|---|---:|---:|---:|---|---:|---:|---|
| Baseline (`--mtp 0 --lookup 0`) | | | | | | — | |
| `--mtp 1 --mtp-depth 2` | | | | | | | |
| `--mtp 1 --mtp-depth 3` | | | | | | | |
| `--mtp 1 --mtp-depth 4` | | | | | | | |
| `--mtp-depth 3 --mtp-adaptive 1 --lookup 3` | | | | | | | |
| `--cuda-graph 0` vs `1` | | | | | | | |
| `--numa-policy sharded` vs `mirror` | | | | | | | |
| `--cpu-threads N` (лучшее) | | | | | | | |
| `--promote 0 / 3 / 6` + `ADAPT_PROMOTE` | | | | | | | |
| `--kv bf16 / q8_0 / q4_0` | | | | | | | |
| Боевой `--serve` (`temp=1.0`, код / текст) | | | | | | | |
