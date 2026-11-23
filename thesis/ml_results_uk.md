# Результати прогнозування (ML)

Усі результати прогнозування в одному місці. Кожне число взято з `results/exports/model_metrics.csv` (експеримент 1) і `results/exports/model_metrics_exp2.csv` (експеримент 2), а показники моделей застосунку — з `models/metadata.json`; значення округлено. Формат — середнє ± стандартне відхилення за 5 частинами крос-валідації. Десятковий роздільник — кома. Найкращий R² для кожної цілі в сценарії виділено жирним.

Одиниці: час — с, CPU — %, RAM і пам'ять GPU — MB.

---

## 1. Експеримент 1 (granite4.1:3b, `src/train.py`)

- **Дані:** `experiment_1_analysis.csv`, n = 802.
- **Перевірка:** вкладена крос-валідація: 5 зовнішніх частин, підбір параметрів на 3 внутрішніх.
- **Моделі:** LinearRegression (базова), RandomForest, XGBoost.
- **Ознаки сценарію `A_with_prompt_tokens`:** task_type, prompt_tokens, num_ctx, prompt_length, cold_start.
- **Ознаки сценарію `B_pre_run`:** task_type, prompt_length, num_ctx, cold_start.
- **Сценарій A** містить `prompt_tokens`. Ця ознака сумується за всі кроки агента, тобто відома лише після запуску (витік інформації).
- **Сценарій B** містить лише ознаки, відомі до запуску.

### 1.1 час запиту (`total_time_s`, с)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| A_with_prompt_tokens | LinearRegression | 0,85 ± 0,08 | 1,56 ± 0,05 | 2,44 ± 0,56 |
| A_with_prompt_tokens | RandomForest | 0,89 ± 0,07 | 1,08 ± 0,14 | 2,10 ± 0,65 |
| A_with_prompt_tokens | XGBoost | **0,90 ± 0,07** | 1,08 ± 0,11 | 1,98 ± 0,65 |
| B_pre_run | LinearRegression | 0,76 ± 0,09 | 1,94 ± 0,09 | 3,13 ± 0,47 |
| B_pre_run | RandomForest | **0,78 ± 0,07** | 1,86 ± 0,09 | 2,99 ± 0,43 |
| B_pre_run | XGBoost | 0,78 ± 0,07 | 1,86 ± 0,05 | 2,99 ± 0,41 |

### 1.2 середнє CPU (`cpu_mean`, %)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| A_with_prompt_tokens | LinearRegression | 0,17 ± 0,09 | 5,39 ± 0,56 | 7,43 ± 1,03 |
| A_with_prompt_tokens | RandomForest | 0,46 ± 0,08 | 4,23 ± 0,48 | 5,97 ± 0,68 |
| A_with_prompt_tokens | XGBoost | **0,50 ± 0,09** | 4,08 ± 0,38 | 5,74 ± 0,55 |
| B_pre_run | LinearRegression | **0,17 ± 0,10** | 5,39 ± 0,56 | 7,45 ± 1,04 |
| B_pre_run | RandomForest | 0,13 ± 0,14 | 5,47 ± 0,52 | 7,58 ± 0,93 |
| B_pre_run | XGBoost | 0,14 ± 0,14 | 5,44 ± 0,53 | 7,54 ± 0,96 |

**Підібрані параметри (найчастіші за частинами):**

| Сценарій | Ціль | Модель | Параметри |
|---|---|---|---|
| A_with_prompt_tokens | total_time_s | RandomForest | max_depth=None, min_samples_leaf=1, n_estimators=500 |
| A_with_prompt_tokens | total_time_s | XGBoost | learning_rate=0.1, max_depth=3, n_estimators=200 |
| A_with_prompt_tokens | cpu_mean | RandomForest | max_depth=10, min_samples_leaf=1, n_estimators=200 |
| A_with_prompt_tokens | cpu_mean | XGBoost | learning_rate=0.05, max_depth=3, n_estimators=500 |
| B_pre_run | total_time_s | RandomForest | max_depth=None, min_samples_leaf=1, n_estimators=500 |
| B_pre_run | total_time_s | XGBoost | learning_rate=0.05, max_depth=3, n_estimators=200 |
| B_pre_run | cpu_mean | RandomForest | max_depth=None, min_samples_leaf=1, n_estimators=500 |
| B_pre_run | cpu_mean | XGBoost | learning_rate=0.05, max_depth=3, n_estimators=200 |

**Висновок:**
- **Час** добре передбачається навіть до запуску: найкращий R² у B — 0,78 (A — 0,90).
- **CPU** до запуску майже не передбачається: найкращий R² у B — 0,17 (A — 0,50). Більшість точності сценарію A для CPU дає `prompt_tokens`, тобто інформація після запуску.

---

## 2. Експеримент 2 (3 моделі, `src/train2.py`)

- **Дані:** `experiment_2_analysis.csv`. Для `gpu_mem_peak_mb` рядки без значення виключено.
- **Перевірка:** 5-кратна крос-валідація **з групуванням за `group_key`**, підбір параметрів на 3 згрупованих внутрішніх частинах. Запити однієї групи мають спільні виміри ресурсів, тож група ніколи не розділяється між навчанням і тестом.
- **Сценарій B** (відомо до запуску): model (one-hot), model_size_b (1,7 / 3 / 8), task_type, prompt_length, num_ctx, concurrent_requests, cold_start.
- **Сценарій B+:** B + pass_number (лише для діагностики дрейфу в межах сесії).

### 2.1 час запиту (`total_time_s`, с)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| B | LinearRegression | 0,61 ± 0,06 | 13,64 ± 0,81 | 20,66 ± 2,34 |
| B | RandomForest | **0,80 ± 0,05** | 8,55 ± 0,79 | 14,96 ± 2,27 |
| B | XGBoost | 0,79 ± 0,05 | 8,65 ± 0,78 | 15,22 ± 2,44 |
| B+ | LinearRegression | 0,61 ± 0,06 | 13,63 ± 0,81 | 20,66 ± 2,34 |
| B+ | RandomForest | **0,80 ± 0,04** | 8,31 ± 0,79 | 14,87 ± 2,31 |
| B+ | XGBoost | 0,79 ± 0,04 | 8,69 ± 0,74 | 15,16 ± 2,24 |

### 2.2 середнє CPU (`cpu_mean`, %)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| B | LinearRegression | 0,15 ± 0,06 | 3,57 ± 0,29 | 5,49 ± 0,55 |
| B | RandomForest | 0,06 ± 0,11 | 3,89 ± 0,30 | 5,77 ± 0,47 |
| B | XGBoost | **0,18 ± 0,06** | 3,51 ± 0,25 | 5,38 ± 0,48 |
| B+ | LinearRegression | 0,39 ± 0,08 | 2,90 ± 0,16 | 4,67 ± 0,66 |
| B+ | RandomForest | 0,46 ± 0,06 | 2,60 ± 0,11 | 4,41 ± 0,56 |
| B+ | XGBoost | **0,51 ± 0,08** | 2,42 ± 0,17 | 4,20 ± 0,64 |

### 2.3 пік RAM Ollama (`ollama_ram_peak_mb`, MB)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| B | LinearRegression | 0,98 ± 0,00 | 208,4 ± 8,7 | 272,2 ± 10,8 |
| B | RandomForest | 0,99 ± 0,00 | 159,3 ± 7,5 | 223,5 ± 11,2 |
| B | XGBoost | **0,99 ± 0,00** | 145,2 ± 7,8 | 205,1 ± 11,5 |
| B+ | LinearRegression | 0,98 ± 0,00 | 208,6 ± 6,9 | 270,9 ± 9,8 |
| B+ | RandomForest | 0,99 ± 0,00 | 153,8 ± 7,9 | 215,4 ± 6,1 |
| B+ | XGBoost | **0,99 ± 0,00** | 141,1 ± 5,3 | 197,6 ± 6,2 |

### 2.4 пік пам'яті GPU (`gpu_mem_peak_mb`, MB)

| Сценарій | Модель | R² | MAE | RMSE |
|---|---|---|---|---|
| B | LinearRegression | 0,41 ± 0,05 | 8,96 ± 0,42 | 11,17 ± 0,51 |
| B | RandomForest | 0,98 ± 0,01 | 0,99 ± 0,17 | 2,08 ± 0,40 |
| B | XGBoost | **0,98 ± 0,01** | 0,97 ± 0,18 | 1,82 ± 0,40 |
| B+ | LinearRegression | 0,41 ± 0,05 | 8,96 ± 0,41 | 11,18 ± 0,50 |
| B+ | RandomForest | 0,99 ± 0,00 | 0,58 ± 0,08 | 1,59 ± 0,32 |
| B+ | XGBoost | **0,99 ± 0,00** | 0,69 ± 0,06 | 1,49 ± 0,32 |

**Підібрані параметри (сценарій B, найчастіші за частинами):**

| Ціль | Модель | Параметри |
|---|---|---|
| total_time_s | RandomForest | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 300}` |
| total_time_s | XGBoost | `{"learning_rate": 0.05, "max_depth": 6, "n_estimators": 300}` |
| cpu_mean | RandomForest | `{"max_depth": null, "min_samples_leaf": 5, "n_estimators": 300}` |
| cpu_mean | XGBoost | `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 300}` |
| ollama_ram_peak_mb | RandomForest | `{"max_depth": null, "min_samples_leaf": 5, "n_estimators": 300}` |
| ollama_ram_peak_mb | XGBoost | `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 300}` |
| gpu_mem_peak_mb | RandomForest | `{"max_depth": 12, "min_samples_leaf": 5, "n_estimators": 300}` |
| gpu_mem_peak_mb | XGBoost | `{"learning_rate": 0.1, "max_depth": 3, "n_estimators": 300}` |

**Найкраща модель за R² (сценарій B):**

> Примітка: це сценарій B на всіх 3402 рядках, разом із num_ctx 512. Моделі застосунку навчено без num_ctx 512 (2268 рядків, 972 групи), XGBoost для всіх цілей: час — R² 0,88, MAE 6,78 с; RAM Ollama — 0,99, 135,4 MB; пам'ять GPU — 0,98, 1,01 MB; CPU — 0,16, 3,67 % (`models/metadata.json`).

| Ціль | Модель | R² | MAE |
|---|---|---|---|
| total_time_s | RandomForest | 0,80 ± 0,05 | 8,55 с |
| cpu_mean | XGBoost | 0,18 ± 0,06 | 3,51 % |
| ollama_ram_peak_mb | XGBoost | 0,99 ± 0,00 | 145,2 MB |
| gpu_mem_peak_mb | XGBoost | 0,98 ± 0,01 | 0,97 MB |

**Висновок:**
- **RAM Ollama** визначається моделлю і передбачається майже ідеально.
- **Час** передбачається добре.
- **CPU** до запуску передбачається слабко (R² 0,18). Додавання `pass_number` (B+) підвищує R² до 0,51, отже, значну частину розкиду CPU дає дрейф у межах сесії.
- **Пам'ять GPU** має високий R², але змінюється лише в дуже вузькому діапазоні, тож практична цінність такого прогнозу мала.

---

## 3. Перевірка «одна модель відкладена» (LOMO)

- **Схема:** навчання на двох моделях, тест на третій.
- **Ознаки:** модель описується лише через model_size_b (плюс task_type, prompt_length, num_ctx, concurrent_requests, cold_start), бо one-hot колонку відкладеної моделі під час навчання не видно.
- **Параметри:** фіксовані, без підбору.

### час запиту (`total_time_s`, с)

| Відкладена модель | Модель | MAE | RMSE | R² | Факт, середнє | Прогноз, середнє |
|---|---|---|---|---|---|---|
| lfm3:1.7b | LinearRegression | 17,71 | 22,20 | −0,46 | 21,73 | 9,63 |
| lfm3:1.7b | RandomForest | 10,28 | 14,74 | 0,36 | 21,73 | 18,53 |
| lfm3:1.7b | XGBoost | 10,24 | 14,72 | 0,36 | 21,73 | 18,53 |
| granite4.1:3b | LinearRegression | 13,89 | 17,54 | 0,11 | 18,53 | 28,13 |
| granite4.1:3b | RandomForest | 9,40 | 12,53 | 0,54 | 18,53 | 21,74 |
| granite4.1:3b | XGBoost | 9,39 | 12,51 | 0,54 | 18,53 | 21,73 |
| granite4.1:8b | LinearRegression | 46,59 | 57,61 | −0,73 | 52,76 | 6,23 |
| granite4.1:8b | RandomForest | 34,28 | 47,89 | −0,20 | 52,76 | 18,54 |
| granite4.1:8b | XGBoost | 34,29 | 47,89 | −0,20 | 52,76 | 18,53 |

### пік RAM Ollama (`ollama_ram_peak_mb`, MB)

| Відкладена модель | Модель | MAE | RMSE | R² | Факт, середнє | Прогноз, середнє |
|---|---|---|---|---|---|---|
| lfm3:1.7b | LinearRegression | 339,9 | 438,8 | −25,96 | 1380,2 | 1718,3 |
| lfm3:1.7b | RandomForest | 1255,3 | 1270,4 | −224,91 | 1380,2 | 2635,5 |
| lfm3:1.7b | XGBoost | 1255,6 | 1271,2 | −225,19 | 1380,2 | 2635,9 |
| granite4.1:3b | LinearRegression | 273,8 | 309,8 | −0,45 | 2635,9 | 2367,6 |
| granite4.1:3b | RandomForest | 1255,8 | 1275,9 | −23,53 | 2635,9 | 1380,1 |
| granite4.1:3b | XGBoost | 1255,6 | 1275,7 | −23,52 | 2635,9 | 1380,2 |
| granite4.1:8b | LinearRegression | 1300,3 | 1375,2 | −5,70 | 6165,0 | 7465,3 |
| granite4.1:8b | RandomForest | 3529,0 | 3548,4 | −43,59 | 6165,0 | 2636,0 |
| granite4.1:8b | XGBoost | 3529,1 | 3548,2 | −43,59 | 6165,0 | 2635,9 |

**Висновок:**
- Прогноз **не переноситься** на модель невідомого розміру.
- Деревні моделі не екстраполюють: для відкладеної моделі вони прогнозують значення, близькі до найближчої відомої моделі.
- Лінійна регресія найближча для RAM, але також помиляється.
- R² для відкладених моделей сильно від'ємні, бо розкид усередині однієї моделі малий; тут змістовніша метрика — MAE.

---

## 4. SHAP: найважливіші ознаки (сценарій B, `src/shap_exp2.py`)

- **Модель:** найкраща деревна модель для кожної цілі (за R² з `model_metrics_exp2.csv`), перенавчена на всіх рядках.
- **Метод:** TreeSHAP; для XGBoost — вбудований TreeSHAP у XGBoost (`pred_contribs`).
- **Групування ознак:** one-hot колонки сумуються за ознакою; «model» = one-hot колонки моделі + model_size_b.
- Значення SHAP не зберігаються в `model_metrics*.csv`, тому тут наведено лише порядок ознак (з виводу `src/shap_exp2.py`). Величини видно на рисунку `15_shap_mean_abs_B.png`.

| Ціль | Модель | Топ-1 | Топ-2 | Топ-3 |
|---|---|---|---|---|
| total_time_s | RandomForest | task_type | model | concurrent_requests |
| cpu_mean | XGBoost | concurrent_requests | task_type | model |
| ollama_ram_peak_mb | XGBoost | model | num_ctx | task_type |
| gpu_mem_peak_mb | XGBoost | num_ctx | model | cold_start |

**Експеримент 1, permutation importance (сценарій B, рисунок 7):** task_type — найважливіша ознака для обох цілей; для CPU друга — cold_start. Числа є лише на рисунку.

---

## 5. Рисунки (`results/figures/`)

| Файл | Що показує |
|---|---|
| `5_predicted_vs_actual.png` | Експеримент 1, сценарій A: прогноз проти факту (поза вибіркою навчання), 2 цілі × 3 моделі |
| `6_predicted_vs_actual_pre_run.png` | Експеримент 1, сценарій B: прогноз проти факту, 2 цілі × 3 моделі |
| `7_permutation_importance_pre_run.png` | Експеримент 1, сценарій B: permutation importance за моделями |
| `13_exp2_predicted_vs_actual_B.png` | Експеримент 2, сценарій B: прогноз проти факту, 4 цілі × 3 моделі |
| `14_shap_beeswarm_total_time_s.png` | SHAP beeswarm, total_time_s |
| `14_shap_beeswarm_cpu_mean.png` | SHAP beeswarm, cpu_mean |
| `14_shap_beeswarm_ollama_ram_peak_mb.png` | SHAP beeswarm, ollama_ram_peak_mb |
| `14_shap_beeswarm_gpu_mem_peak_mb.png` | SHAP beeswarm, gpu_mem_peak_mb |
| `15_shap_mean_abs_B.png` | Середнє \|SHAP\| за ознаками для 4 цілей (сценарій B) |
| `8_drift_time_by_pass_experiment_2_granite8b.png` | Дрейф часу за проходами, granite4.1:8b (пояснює сценарій B+) |
| `8_drift_time_by_pass_experiment_2_granite3b.png` | Дрейф часу за проходами, granite4.1:3b |
| `8_drift_time_by_pass_experiment_2_lfm3.png` | Дрейф часу за проходами, lfm3:1.7b |

---

## 6. Обмеження

- **Витік у сценарії A (експеримент 1):** `prompt_tokens` відома лише після запуску, тож сценарій A показує верхню межу, а не реальний прогноз до запуску.
- **Виміри на рівні групи (експеримент 2):** ресурси вимірюються для всієї групи одночасних запитів і копіюються в кожен запит. Через це крос-валідація згрупована, а ефективна кількість незалежних спостережень для ресурсних цілей — кількість груп, а не рядків.
- **Дрейф CPU в межах сесії:** він значно впливає на CPU (див. B+), але `pass_number` не можна знати заздалегідь як властивість задачі; причина дрейфу невідома. Незафіксоване оновлення Ollama — можливий чинник, а не підтверджена причина.
- **Вузький діапазон пам'яті GPU:** високий R² не означає практично корисний прогноз.
- **Лише 3 моделі й 3 розміри:** прогноз не переноситься на модель невідомого розміру (LOMO).
- **Одне обладнання, версія Ollama не записувалась для кожного запуску:** результати можуть не переноситися на інше залізо чи версії. Експеримент 1 — 0.40.13; експеримент 2: сесія granite4.1:8b — 0.40.15, сесії granite4.1:3b і lfm3:1.7b — не зафіксовано (Ollama оновлюється автоматично).
- **Невеликі сітки параметрів:** підбір гіперпараметрів обмежено малою сіткою.
- **Значення SHAP:** розраховано на вибірці з 800 рядків для однієї перенавченої моделі; числові значення у CSV не зберігаються.
