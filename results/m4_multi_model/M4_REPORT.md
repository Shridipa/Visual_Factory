# M4 Multi-Model Evaluation & Knob Failure Analysis (`tasks/confirm_v1/`)

## 1. Paired Stratified Comparison (`stratified_18`: all `6` task types × `3` difficulties)

| Arm / Model | Condition | Evaluated | Correct | Accuracy | Wilson 95% CI | Parse Fail | Mean Lat (ms) |
|---|---|---:|---:|---:|---|---:|---:|
| `qwen3_vl_4b_instruct_18_qo` | `question_only` | 18/18 | 7 | **38.89%** | [20.3%, 61.4%] | 0 | 154.74 |
| `qwen3_vl_4b_instruct_18_iq` | `image_question` | 18/18 | 5 | **27.78%** | [12.5%, 50.9%] | 0 | 1673.5 |
| `gemini_2_5_flash_strat18` | `image_question` | 18/18 | 5 | **27.78%** | [12.5%, 50.9%] | 2 | 13851.13 |
| `gemini_3_5_flash_lite_strat18` | `image_question` | 18/18 | 11 | **61.11%** | [38.6%, 79.7%] | 0 | 4788.17 |
| `m311_18` | `neuro-symbolic` | 18/18 | 18 | **100.00%** | [82.4%, 100.0%] | 0 | 52982.49 |

## 2. Full Held-Out Dataset Comparison (`n=180`, `tasks/confirm_v1/`)

| Arm / Model | Condition | Evaluated | Correct | Accuracy | Wilson 95% CI | Parse Fail | Mean Lat (ms) |
|---|---|---:|---:|---:|---|---:|---:|
| `qwen3_vl_4b_instruct_180_qo` | `question_only` | 180/180 | 57 | **31.67%** | [25.3%, 38.8%] | 0 | 155.35 |
| `qwen3_vl_4b_instruct_180_iq` | `image_question` | 180/180 | 51 | **28.33%** | [22.3%, 35.3%] | 0 | 1705.72 |
| `m311_180` | `neuro-symbolic` | 180/180 | 178 | **98.89%** | [96.0%, 99.7%] | 1 | 51524.4 |

## 3. Quota-Capped Partial Cloud Runs (Gemini Free Tier `20 RPD` Limit)

- **`gemini_3_5_flash_54_iq`**: `5/13` (`38.46%`, before hitting HTTP `429` daily free-tier cap)
- **`gemini_3_flash_iq_54_run1`**: `5/7` (`71.43%`, before hitting HTTP `429` daily free-tier cap)

## 4. Paired Exact McNemar Statistical Tests

- **`gemini_3_5_lite_vs_qwen3_vl_18`** (`n=18`): `61.11%` vs `27.78%` (`delta=+33.33 pp`, discordant `a_only=7, b_only=1`, exact `p=0.070312`)
- **`gemini_3_5_lite_vs_gemini_2_5_flash_18`** (`n=18`): `61.11%` vs `27.78%` (`delta=+33.33 pp`, discordant `a_only=6, b_only=0`, exact `p=0.03125`)
- **`gemini_2_5_flash_vs_qwen3_vl_18`** (`n=18`): `27.78%` vs `27.78%` (`delta=+0.00 pp`, discordant `a_only=1, b_only=1`, exact `p=1.0`)
- **`m311_vs_gemini_3_5_lite_18`** (`n=18`): `100.00%` vs `61.11%` (`delta=+38.89 pp`, discordant `a_only=7, b_only=0`, exact `p=0.015625`)
- **`m311_vs_gemini_2_5_flash_18`** (`n=18`): `100.00%` vs `27.78%` (`delta=+72.22 pp`, discordant `a_only=13, b_only=0`, exact `p=0.000244`)
- **`qwen3_vl_iq_vs_qo_180`** (`n=180`): `28.33%` vs `31.67%` (`delta=-3.33 pp`, discordant `a_only=32, b_only=38`, exact `p=0.550413`)
- **`m311_vs_qwen3_vl_direct_180`** (`n=180`): `98.89%` vs `28.33%` (`delta=+70.56 pp`, discordant `a_only=128, b_only=1`, exact `p=0.0`)

## 5. Repeatability (`temperature=0.0`, `seed=42`, Run 1 vs Run 2)

- **`qwen3-vl:4b-instruct`** (`n=54`): Raw exact match = `100.00%`, Parsed answer match = `100.00%`, Correctness flips = `0 + 0`

## 6. Deterministic Failure Diagnosis Summary

- **`gemini_3_5_flash_lite_strat18`** (`7` incorrect/failed): `off_by_one_counting`: 5, `oneway_reversal_trap`: 1, `other_spatial_reasoning`: 1
- **`gemini_2_5_flash_strat18`** (`13` incorrect/failed): `other_spatial_reasoning`: 4, `off_by_one_counting`: 4, `output_format_error`: 2, `multi_floor_connectivity`: 2, `oneway_reversal_trap`: 1
- **`gemini_3_5_flash_54_iq`** (`8` incorrect/failed): `off_by_one_counting`: 7, `other_spatial_reasoning`: 1
- **`qwen3_vl_4b_instruct_180_iq`** (`129` incorrect/failed): `other_spatial_reasoning`: 60, `off_by_one_counting`: 50, `multi_floor_connectivity`: 9, `oneway_reversal_trap`: 8, `blocked_door_trap`: 2

## 7. Key Knob Insights (`tasks/confirm_v1/`, `n=180` Direct vs `M3.11`)

- **`difficulty`** — Qwen-180: [1: 25.0% (n=60), 2: 26.7% (n=60), 3: 33.3% (n=60)] | Gemini 3.5 Lite-18: [1: 50.0% (n=6), 2: 83.3% (n=6), 3: 50.0% (n=6)] | M3.11-180: [1: 100.0% (n=60), 2: 100.0% (n=60), 3: 96.7% (n=60)]
- **`floors`** — Qwen-180: [1: 29.3% (n=150), 2: 10.0% (n=20), 3: 50.0% (n=10)] | Gemini 3.5 Lite-18: [1: 60.0% (n=15), 2: 50.0% (n=2), 3: 100.0% (n=1)] | M3.11-180: [1: 98.7% (n=150), 2: 100.0% (n=20), 3: 100.0% (n=10)]
- **`blocked_doors`** — Qwen-180: [0: 26.7% (n=90), 1: 26.7% (n=60), 2: 36.7% (n=30)] | Gemini 3.5 Lite-18: [0: 55.6% (n=9), 1: 83.3% (n=6), 2: 33.3% (n=3)] | M3.11-180: [0: 100.0% (n=90), 1: 98.3% (n=60), 2: 96.7% (n=30)]
- **`one_way`** — Qwen-180: [0: 28.0% (n=150), 1: 35.0% (n=20), 2: 20.0% (n=10)] | Gemini 3.5 Lite-18: [0: 66.7% (n=15), 1: 50.0% (n=2), 2: 0.0% (n=1)] | M3.11-180: [0: 99.3% (n=150), 1: 100.0% (n=20), 2: 90.0% (n=10)]
- **`blocked_shortcut_trap`** — Qwen-180: [False: 22.6% (n=106), True: 36.5% (n=74)] | Gemini 3.5 Lite-18: [False: 36.4% (n=11), True: 100.0% (n=7)] | M3.11-180: [False: 99.1% (n=106), True: 98.7% (n=74)]
- **`oneway_shortcut_trap`** — Qwen-180: [False: 21.3% (n=89), True: 35.2% (n=91)] | Gemini 3.5 Lite-18: [False: 50.0% (n=8), True: 70.0% (n=10)] | M3.11-180: [False: 100.0% (n=89), True: 97.8% (n=91)]

## 8. Figures & Data Tables

- `figures/fig1_model_comparison.png`
- `figures/fig2_task_difficulty_heatmap.png`
- `figures/fig3_knob_degradation.png`
- `figures/fig4_failure_diagnosis.png`
- `analysis/m4_summary.json`
- `analysis/knob_sensitivity.csv` & `analysis/knob_sensitivity.json`
- `analysis/failure_diagnosis_cases.csv` & `analysis/failure_sample_60.csv`
