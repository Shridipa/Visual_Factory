# Visual Task Factory — Floor-Plan Graph Reasoning Benchmark

**Track 02: Visual Task Factory**
A deterministic synthetic task factory, independent NetworkX verifier, multi-stage validation harness, and multi-model visual evaluation suite for constrained floor-plan navigation and emergency-egress reasoning.

---

## 1. Application Context & Why Visual Errors Matter

Automated floor-plan interpretation underpins **emergency evacuation routing, fire-safety compliance checking, accessibility auditing, and robotics navigation**. In real facilities, topological errors are dangerous:
- Missing a **blocked corridor** (`[X]` red barrier) routes occupants toward an impassable hazard.
- Reversing a **one-way security door** (directional arrow) sends an agent through an exit-only turnstile.
- Missing a **critical bottleneck door** underestimates single-point-of-failure evacuation risks.
- Skipping a **stairwell transition** (`S#`) breaks multi-floor egress planning.

Standard VQA datasets cannot isolate these failures cleanly because answers often leak through text priors or lack formal ground-truth verification. Our Visual Task Factory solves this by generating paired vector-rendered floor plans (`SceneSpec`), questions, and exact answers solved independently via formal graph algorithms.

---

## 2. System Architecture & Independent Ground-Truth Verification

1. **Parametric Scene Synthesis (`factory/`):** Generates single- and multi-floor building graphs (`1–3` floors, `5–13` rooms, `24×18` to `36×26` grids) with labeled rooms (`Room A..M`), exterior exits (`E1..`), labeled doorways (`D1..`), red-`X` blocked doors, directional one-way doors, inter-floor stairs (`S1..`), labeled distractors (`OBJ-##` inside rooms), and visual robustness knobs (`contrast`, `label_noise`).
2. **Independent Formal Reference Solver:** Ground-truth answers are computed deterministically over the directed floor graph using **NetworkX** shortest paths, reachability BFS, and edge-cut criticality checks — completely independent of every evaluated VLM.
3. **Zero-Leakage Blinded Evaluation (`eval/`):** Models receive only `BlindedTask` (image PNG + natural-language question + strict `SYSTEM_INSTRUCTION`), never `SceneSpec`, ground-truth answers, or metadata. Both `accuracy_over_planned` and `accuracy_over_parsed` are reported separately, with parse failures and HTTP errors preserved verbatim in `predictions.jsonl`.

### Six Task Families & Difficulty Knobs
| Task Type | Visual & Topological Skill Tested | Answer Type |
|---|---|---|
| `shortest_route` | Minimum-door egress path avoiding red-`X` blocked doors | `int` |
| `blocked_door` | Whether blocking a named door forces a longer route | `Yes` / `No` |
| `critical_door` | Counting or identifying single-point-of-failure cut doors | `int` / `D#` |
| `reachable_rooms` | Bounded BFS room reachability within `k` doors | `int` |
| `one_way_doors` | Directed shortest route obeying directional arrows (or `-1` if unreachable) | `int` |
| `multi_floor` | Shortest egress across stairwell-connected floors (`1–3` floors) | `int` |

Each dataset contains **`180` tasks** (`6` task types × `3` difficulties × `10` seeds): `tasks/pilot_v2/` (dev) and `tasks/confirm_v1/` (frozen held-out confirmation set).

---

## 3. Validation & Audit Evidence

- **Automated Validation Gates (`AUDIT.md`, `tests/`):** Automated structural, geometry, minimum wall-margin clearance, arrow/symbol visibility, independent NetworkX cross-checks, and solver agreement suites pass across frozen datasets (`tasks/pilot_v2/` SHA-256 `873cb5b2804e89100a29238ba1f0fddfb3ad396418dcdd2b3095e31519f39d49`).
- **Perceptual Solvability Proof (`results/m3_11/M3_11_REPORT.md`):** Using separated doorway ROI perception channels + graph integrity validation + NetworkX solver dispatch, even the small local `qwen3-vl:4b-instruct` checkpoint achieves **`180/180` (`100.00%`)** on `pilot_v2` and **`178/180` (`98.89%`)** on unseen `confirm_v1`, proving the rendered images carry clean, unambiguous visual evidence.
- **Forensic Audit Discipline (`results/m3_10_forensic_audit/`):** An earlier forensic audit uncovered horizontal `D3` doorway artifacts, `29` false-positive one-way predictions, validator bypasses, and decoding nondeterminism in `M3.9`, which `M3.11` resolved via separated visual channels, explicit `"uncertain"` states, mandatory integrity gating, and `temperature=0.0, seed=42` decoding.

---

## 4. Multi-Model Benchmark Findings (`tasks/confirm_v1/`)

All evaluations were executed on the untouched **`tasks/confirm_v1/`** held-out benchmark using identical blinded prompts, `temperature=0.0`, and `seed=42`. *(Cloud API runs operated under Gemini Free Tier's `20` requests/day cap per model, so full cross-model comparison uses the balanced `stratified_18` slice — 1 task per every `(task_type, difficulty)` cell — alongside full `180`-task local runs.)*

### 4.1 Paired Stratified Comparison (`stratified_18`, `n = 18`, `0` inference errors)
| Model / Arm | Setting | Correct | Accuracy | Wilson 95% CI | Parse Failures | Mean Latency |
|---|---|---:|---:|---|---:|---:|
| `qwen3-vl:4b-instruct` | `question_only` (blind) | `7/18` | **38.89%** | `[20.3%, 61.4%]` | `0` | `154.7 ms` |
| `qwen3-vl:4b-instruct` | Direct VLM (`image_question`) | `5/18` | **27.78%** | `[12.5%, 50.9%]` | `0` | `1,673.5 ms` |
| `gemini-2.5-flash` | Direct VLM (`image_question`) | `5/18` | **27.78%** *(31.25% parsed)* | `[12.5%, 50.9%]` | `2` | `13,851.1 ms` |
| `gemini-3.5-flash-lite` | Direct VLM (`thinking_level=LOW`) | `11/18` | **61.11%** | `[38.6%, 79.7%]` | `0` | `4,788.2 ms` |
| `M3.11` (`qwen3-vl:4b-instruct`) | Decomposed ROI + NetworkX | `18/18` | **100.00%** | `[82.4%, 100.0%]` | `0` | `52,982.5 ms` |

### 4.2 Full Held-Out Dataset Comparison (`n = 180`)
| Model / Arm | Setting | Correct | Accuracy | Wilson 95% CI | Exact McNemar vs. Direct 4B |
|---|---|---:|---:|---|---|
| `qwen3-vl:4b-instruct` | `question_only` (blind) | `57/180` | **31.67%** | `[25.3%, 38.8%]` | `p = 0.550` (`32` vs `38` discordant) |
| `qwen3-vl:4b-instruct` | Direct VLM (`image_question`) | `51/180` | **28.33%** | `[22.3%, 35.3%]` | Baseline |
| `M3.11` (`qwen3-vl:4b-instruct`) | Decomposed ROI + NetworkX | `178/180` | **98.89%** | `[96.0%, 99.7%]` | **`+70.56 pp`** (`p = 0.0`, `128` vs `1`) |

- **Quota-capped partial cloud runs:** Before hitting Google's daily `20 RPD` Free Tier limit (`429 RESOURCE_EXHAUSTED`), `gemini-3.5-flash` (`LOW`) scored **`5/13` (`38.46%`)** on `54_iq` (`+ 3/6` in preflight) and `gemini-3-flash-preview` (`LOW`) scored **`5/7` (`71.43%`)**. `gemini-3.1-pro-preview` had `limit: 0` on Free Tier; `gemini-2.5-pro` and `gemini-2.5-flash-lite` returned `404 NOT_FOUND` (retired for new users).
- **Direct VLM Repeatability (`temperature=0.0, seed=42`):** Re-running `qwen3-vl:4b-instruct` over `54` stratified tasks achieved **`100.00%`** exact raw string agreement (`54/54`), **`100.00%`** parsed agreement, and **`0`** correctness flips.

---

## 5. Key Scientific Findings: Model Strengths & Weaknesses

1. **Holistic Reasoning Bottleneck (`+70.56 pp` Decomposition Gap):** The exact same `qwen3-vl:4b-instruct` weights achieve `28.33%` when answering directly from the whole image, **`31.67%` without the image (`question_only`)**, and **`98.89%`** when decomposed into symbol extraction + NetworkX solving (`M3.11`). Small VLMs fail not because symbols are illegible, but because they cannot reliably run multi-hop constrained BFS in weights/context alone.
2. **Off-by-One Exit Door Counting Across Frontier Gemini Models:** Across `157` deterministically diagnosed errors (`results/m4_multi_model/analysis/failure_diagnosis_cases.csv`), **`off_by_one_counting`** accounted for **`5/7` (`71.4%`)** errors on `gemini-3.5-flash-lite` and **`7/8` (`87.5%`)** errors on `gemini-3.5-flash`. Chain-of-thought traces in `results/m4_multi_model/analysis/failure_sample_60.csv` show the models correctly trace room-to-room interior doors until reaching the room containing `E1`, then stop one door short instead of counting the exterior exit door transition (`E1`) itself.
3. **One-Way Arrow Collapse (`0%` Across Both Direct Gemini Arms):** While `gemini-3.5-flash-lite` excels on local binary/cut checks (`100%` on `blocked_door` and `critical_door`), **both** `gemini-2.5-flash` and `gemini-3.5-flash-lite` scored **`0%` (`0/3`)** on `one_way_doors`, and `qwen3-vl:4b-instruct` scored only `23.3%` (`7/30`), compared with `96.7%` (`29/30`) for `M3.11`.
4. **Blind Prior Collapse in `question_only` Control:** Without the image, `qwen3-vl:4b-instruct` defaults heavily to common priors (`3`: `44×`, `-1`: `30×`, `0`: `27×`, `'No'`: `23×`), accidentally scoring `100%` (`12/12`) on `unreachable` routes solely because it always outputs `-1` on one-way prompts — whereas `qwen3-vl` WITH the image scores `0%` (`0/12`) on `unreachable` and `25.0%` (`8/32`) on long `6+`-door routes.

### Visual Summary
- `results/m4_multi_model/figures/fig1_model_comparison.png` — Paired `n=18` and full `n=180` accuracies with Wilson 95% CIs
- `results/m4_multi_model/figures/fig2_task_difficulty_heatmap.png` — `6` task types × `d1–d3` accuracy heatmaps
- `results/m4_multi_model/figures/fig3_knob_degradation.png` — Degradation curves across difficulty, floors, blocked doors, one-way doors, room count, and route length
- `results/m4_multi_model/figures/fig4_failure_diagnosis.png` — Failure signature shares and `Run 1 vs Run 2` repeatability
- `results/m4_multi_model/figures/fig5_case_studies.png` — Side-by-side floor-plan case studies comparing VLM predictions vs. `M3.11` and NetworkX ground truth

---

## 6. Reproducing & Running the Pipeline

```bash
# 1. Verify full test suite
python -m pytest -q

# 2. Generate M4 stratified selections and run evaluations
python -m eval.benchmark select
python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_qwen --provider ollama --model qwen3-vl:4b-instruct --temperature 0.0 --seed 42 --one-per-type

# 3. Recompute M4 tables, knob curves, failure sample, and figures offline
python -m eval.benchmark analyze
```

---

## 7. Honest Limitations

1. **Free-Tier API Quotas (`20 RPD`):** Gemini cloud comparisons cover the balanced `18`-cell `stratified_18` slice completely (`0` errors on `gemini-2.5-flash` and `gemini-3.5-flash-lite`), while `54`-task cloud expansion hit daily HTTP `429` caps (`gemini-3.5-flash` at `13`, `gemini-3-flash-preview` at `7`). Full `180`-task evaluation covers `qwen3-vl:4b-instruct` (`IQ`, `QO`) and `M3.11`.
2. **Synthetic Vector Domain:** Images are clean axis-aligned vector floor plans rather than scanned architectural blueprints; `rotation` was fixed at `0` across all `180` tasks in `pilot_v2` and `confirm_v1`, and `contrast`/`label_noise`/`distractors` covary `1:1` with `difficulty` in `confirm_v1`.
3. **Failure Diagnosis Triage:** Categories in `analysis/failure_diagnosis_cases.csv` are deterministic structural signatures (`blocked_door_trap`, `oneway_reversal_trap`, `off_by_one_counting`, `multi_floor_connectivity`, `output_format_error`), verified against raw CoT snippets in `analysis/failure_sample_60.csv`.
