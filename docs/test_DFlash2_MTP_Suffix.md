# План тестирования и поиска максимальной скорости генерации (`DFlash2 + MTP + Suffix`)

Документ описывает набор тестов и бенчмарков для валидации гибридного спекулятивного декодирования **`DFlash2 + MTP + Suffix`** в `Strata-V100` и систематического поиска конфигурации с максимальной скоростью генерации (`tok/s`) на **Tesla V100 32GB** (`<v100-host>`).

---

## 0. Подготовка стенда

1. **Сборка с CUDA `sm_70` и тестами:**
   ```bash
   cmake -S . -B build-v100 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_ENABLE_CUDA=ON \
     -DCMAKE_CUDA_ARCHITECTURES=70 \
     -DSTRATA_BUILD_TESTS=ON
   cmake --build build-v100 -j "$(nproc)" \
     --target strata draft_policy_test suffix_drafter_test coupled_draft_test \
              spec_prob_test dflash2_attention_test dflash2_overflow_test spec_verify_parity
   ```

2. **Чекпоинты драфтеров:**
   - **Qwen3.8-Flash-Next (`strata`):**
     - MTP: `--mtp /opt/models/flash_next/strata/mtp`
     - DFlash2:
       ```bash
       hf download incoai/Qwen3.8-Flash-Next-DFlash2 \
         config.json model.safetensors \
         --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 \
         --local-dir /opt/models/flash_next/dflash2
       ```
   - **NemoChonk-Nano-95B (`strata-nemochonk`):**
     - MTP: `--mtp /opt/models/mistral5_nano_95b/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
     - DFlash2: `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`--dflash2 /opt/models/mistral5_nano_95b/dflash2`)
     - Все ключи этого плана унифицированы между `strata` и `strata-nemochonk` (`--spec`, `--dflash2`, `--dflash2-block`, `--dflash2-q8`, `--mtp`, `--mtp-max-t`, `--spec-min-p`, `--spec-long-ctx`, `--suffix-draft`, `--lookup-chain`, `--lookup-chain-min`, `--hybrid-mode`, `--vram-reserve-mib`, `--kv int8`, `--max-new`, `--temperature`, `STRATA_HYBRID_ALTERNATE=1`, `STRATA_DECODE_TIMING=1`). Исключение: `--mtp-q4` относится только к `strata` (в `strata-nemochonk` квантование MTP задаётся самим GGUF-файлом в `--mtp`).

3. **Общие правила чистых замеров:**
   - Остановить сторонние клиенты и фоновые GPU-процессы (`nvidia-smi` должен показывать свободную карту).
   - Для сравнения чистой скорости генерации фиксировать: `reused=0` (отключать/перезапускать conversation cache между рукавами), `--max-new 256` (или `512` для длинных ответов), медиана по **3 прогонам** после 1 прогревочного прогона.
   - Включать `STRATA_DECODE_TIMING=1` (в `--serve`), чтобы видеть разбивку `dt_run` (verify), `dt_commit`, `dt_draft` и строку `hybrid draft (...)` в `stderr`.

---

## 1. Этап 0 — Обязательные тесты корректности (Gate до замеров скорости)

Перед поиском максимума `tok/s` убедиться, что все проверки проходят без ошибок и расхождений токенов:

1. **CPU unit-тесты политики и спекуляции:**
   ```bash
   ctest --test-dir build-v100 --output-on-failure \
     -R "draft_policy_test|suffix_drafter_test|coupled_draft_test|spec_prob_test"
   ```
2. **GPU-тесты DFlash2 и верификатора:**
   ```bash
   ctest --test-dir build-v100 --output-on-failure \
     -R "dflash2_attention_test|dflash2_overflow_test|spec_verify_parity"
   ```
3. **Greedy Bit-Exact Parity (CLI, `--temperature 0`, 256+ токенов):**
   - База: `--spec 1 --temperature 0` (без драфтеров).
   - Сравнить выход бит-в-бит с:
     - `--dflash2 <D2> --mtp <MTP> --spec 8 --suffix-draft 3 --lookup-chain 2 --hybrid-mode auto --temperature 0`
     - `--hybrid-mode dflash2`, `--hybrid-mode mtp`, `--hybrid-mode long-ctx --spec-long-ctx 128`
   - Критерий: 100% совпадение всех токенов, `0` ошибок `dflash2: append_features at position ...`.
4. **Forced-Switch Stress Test (`STRATA_HYBRID_ALTERNATE=1`):**
   - Запуск с `STRATA_HYBRID_ALTERNATE=1` (принудительное чередование `DFlash2 ↔ MTP` каждый раунд) на 256+ токенах в CLI и в `--serve` (минимум 2 хода диалога с resume из conversation cache и `merged` первым окном).
   - Критерий: 100% битовое совпадение с greedy baseline и стабильный acceptance rate у обоих драфтеров.
5. **Stochastic Sampling Parity:**
   - Прогон с `--temperature 0.7`, `STRATA_SPEC_COUPLED=1`, `STRATA_SPEC_PROB=1`, `STRATA_HYBRID_ALTERNATE=1`.
   - Критерий: отсутствие `NaN`, ошибок CUDA и деградации acceptance.
6. **Регрессия протокола `--serve`:**
   ```bash
   python3 -m unittest serve.test_server
   ```

---

## 2. Этап 1 — Базовая матрица режимов (7 рукавов × 4 типа нагрузки)

Цель этапа: понять, на каких классах задач и длинах контекста выигрывает каждый драфтер и даёт ли гибрид чистый прирост `tok/s` относительно лучшего одиночного драфтера.

### Рукава сравнения

| ID | Конфигурация | Ключевые флаги |
|---|---|---|
| **A0** | Plain decode (baseline) | `--spec 1 --suffix-draft 0 --lookup-chain 0` |
| **A1** | MTP only | `--mtp <MTP> --spec 4 --suffix-draft 0 --lookup-chain 0` |
| **A2** | MTP + Suffix + Chain | `--mtp <MTP> --spec 6 --mtp-max-t 4 --suffix-draft 3 --lookup-chain 2` |
| **A3** | DFlash2 only | `--dflash2 <D2> --spec 8 --dflash2-block 8 --suffix-draft 0 --lookup-chain 0` |
| **A4** | DFlash2 + Suffix + Chain | `--dflash2 <D2> --spec 8 --dflash2-block 6 --suffix-draft 3 --lookup-chain 2` |
| **A5** | **Hybrid Auto** | `--dflash2 <D2> --mtp <MTP> --spec 8 --hybrid-mode auto --suffix-draft 3 --lookup-chain 2` |
| **A6** | **Hybrid Long-Ctx** | `--dflash2 <D2> --mtp <MTP> --spec 8 --hybrid-mode long-ctx --spec-long-ctx 2048 --suffix-draft 3 --lookup-chain 2` |

### 4 тестовые нагрузки (Workloads)

| Код | Профиль нагрузки | Длина промпта | `max_new` | Что проверяет |
|---|---|---:|---:|---|
| **W1** | Проза / рассуждения (GSM8K / MATH / эссе) | 512–1 024 | 256 | Чистая точность DFlash2 vs MTP при малом числе повторов |
| **W2** | Редактирование кода / рефакторинг с контекстом файла | 1 024–1 800 | 512 | Максимальный выигрыш `Suffix` override + `lookup-chain` поверх нейро-драфтеров |
| **W3** | Переход через границу кольца DFlash2 (2047 токенов) | 1 900 → 2 500 | 512 | Способность `auto` и `long-ctx` вовремя переключиться с DFlash2 на MTP |
| **W4** | Длинный контекст (большой файл / длинный диалог) | 8 192–16 384 | 256 | Преимущество MTP (32K окно) над DFlash2 (2047 окно) и стоимость `verify` на длинном контексте |

---

## 3. Этап 2 — Поиск максимума `tok/s` (параметрический Sweep)

После выявления 2–3 сильнейших рукавов из Этапа 1 провести поэтапный sweep параметров (по принципу «одна ось за раз», фиксируя лучший результат предыдущей оси):

### 3.1. Ширина окна и размер блока (`--spec`, `--dflash2-block`, `--mtp-max-t`)
На V100 при MoE-оффлоаде стоимость верификации растёт с шириной окна `T` (больше уникальных экспертов активируется за окно). Слишком большой блок DFlash2 (`8`) может проигрывать блоку `4–6` по `tok/s` даже при более высоком acceptance length.
- Перебрать комбинации:
  - `--dflash2-block` ∈ `{4, 5, 6, 8}`
  - `--mtp-max-t` ∈ `{3, 4, 5, 6}`
  - `--spec` ∈ `{4, 6, 8}` (всегда `>= max(dflash2_block, mtp_max_t)`)
- **Что смотреть:** `tok/s`, `accepted per round`, `verify window ms/round`, количество CPU-экспертов за раунд (`CPU experts ... distinct / routed per layer`).

### 3.2. Порог уверенности (`--spec-min-p`)
Обрезает «хвост» неуверенных драфтов до запуска `ver.run(...)`, экономя время верификации и CPU/PCIe-экспертов.
- Перебрать: `--spec-min-p` ∈ `{0.0, 0.25, 0.40, 0.50, 0.65, 0.75}`.
- Проверить отдельно для greedy (`--temperature 0`) и sampled (`--temperature 0.7`, `STRATA_SPEC_COUPLED=1`, `STRATA_SPEC_PROB=1`).
- *Примечание:* в greedy DFlash2 вероятности слотов равны `1.0`, поэтому `--spec-min-p` влияет на DFlash2 только в sampled-режиме (`STRATA_SPEC_COUPLED=1`), а на MTP — всегда.

### 3.3. Тюнинг Suffix и Lookup-Chain (`--suffix-draft`, `--lookup-chain`, `--lookup-chain-min`)
- Перебрать на нагрузках **W1** (проза) и **W2** (код):
  - `--suffix-draft` ∈ `{0, 2, 3, 4}`
  - `--lookup-chain` ∈ `{0, 1, 2, 3}`
  - `--lookup-chain-min` ∈ `{3, 4, 5}`
- Проверить, не проседает ли **W1** (проза) при агрессивном `--lookup-chain` (контроль: падение не более 1% на прозе при росте на коде).

### 3.4. Порог переключения контекста (`--hybrid-mode long-ctx` vs `auto`)
- На нагрузках **W3** (2K) и **W4** (8K–16K) сравнить:
  - `--hybrid-mode auto`
  - `--hybrid-mode long-ctx --spec-long-ctx` ∈ `{1536, 2048, 3072, 4096}`
- **Что смотреть:** в `stderr` долю окон `dflash2` vs `mtp` и их индивидуальный acceptance (`dflash2 X/Y`, `mtp A/B`).

### 3.5. Квантование MTP-ветки (`--mtp-q4`)
Уменьшает время раундов MTP и экономит VRAM под экспертный кэш (что особенно важно, когда загружены сразу два драфтера!).
- Перебрать: без `--mtp-q4` (Q8_0), `--mtp-q4 proj`, `--mtp-q4 head`, `--mtp-q4 all`.
- **Что смотреть:** падение времени `mtp ms/round`, прирост числа резидентных экспертов в VRAM, изменение acceptance MTP.

### 3.6. Баланс VRAM между двумя драфтерами и Expert Cache
Загрузка одновременно `DFlash2 + MTP` забирает ~`2.3 GiB` VRAM вместо ~`1.0 GiB`, что уменьшает размер `expert_cache` на ~1.3 GiB на одной V100 32GB.
- Замерить `cache_hits / lookups` и `CPU experts distinct/layer` в **A1 (MTP only)**, **A3 (DFlash2 only)** и **A5 (Hybrid)**.
- Проверить влияние `--vram-reserve-mib` (минимально безопасный резерв без OOM) и `--kv int8` + `--mtp-q4 all`, чтобы вернуть максимум слотов в `expert_cache`.
- **Ключевой вопрос эксперимента:** перевешивает ли рост acceptance от гибрида потерю ~1.3 GiB VRAM под эксперты на конкретной квантизации модели (Q2_0 / IQ3_S / Q4)?

### 3.7. Режимы семплинга и `--serve`
- Прогнать лучший пресет из пп. 3.1–3.6 в `--serve` через `bench/run_v100_bench.py` (или OpenAI-совместимые HTTP-запросы к `--serve`):
  - Greedy: `temperature=0`
  - Sampled: `temperature=0.7, top_p=0.95` с `STRATA_SPEC_COUPLED=1 STRATA_SPEC_PROB=1`
- Прогнать мульти-турн диалог (3–5 ходов с включённым conversation cache) и убедиться, что `hybrid draft` не деградирует после resume (где DFlash2 сбрасывает кольцо, а MTP восстанавливает K/V — здесь гибрид должен дать дополнительное преимущество на первых раундах после resume!).

---

## 4. Шаблон фиксации результатов

| Рукав / Пресет | Нагрузка | `tok/s` (med) | `tok/round` (acc len) | `round_ms` | `dt_run` ms | `dt_draft` ms | DFlash2 win (acc%) | MTP win (acc%) | Suffix win (acc%) | Chain win (acc%) | VRAM cache hit% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 Plain | W1 | | 1.00 | | | 0.0 | — | — | — | — | |
| A1 MTP only | W1 | | | | | | — | | — | — | |
| A3 DFlash2 only | W1 | | | | | | | — | — | — | |
| A5 Hybrid auto | W1 | | | | | | | | | | |
| A5 Hybrid auto | W2 | | | | | | | | | | |
| A6 Hybrid long-ctx | W3 | | | | | | | | | | |
| A6 Hybrid long-ctx | W4 | | | | | | | | | | |

---

## 5. Критерии выбора оптимальной конфигурации

1. **Главный критерий:** максимальная медианная скорость генерации **`tok/s`** (а не только `accepted tokens/round`, т.к. широкое окно или второй драфтер могут замедлить `verify` или уменьшить `expert_cache`).
2. **Диагностика узкого места:**
   - Если `dt_draft` < 10% от `round_ms`, а `dt_run` сильно растёт с `T` → уменьшать `--dflash2-block` / `--mtp-max-t` или поднимать `--spec-min-p`.
   - Если в гибриде `VRAM cache hit%` упал заметно ниже одиночного драфтера → включить `--mtp-q4 all` и снизить `--vram-reserve-mib` до безопасного минимума.
   - Если на `W4` (8K–16K) `auto` тратит раунды на ре-пробинг слабого DFlash2 → использовать `--hybrid-mode long-ctx --spec-long-ctx 2048`.
   - Если после resume из conversation cache DFlash2 имеет низкий acceptance на первых 10–20 раундах → гибрид (`auto`) автоматически отдаст приоритет MTP, у которого K/V сохраняется в кэше диалога.
