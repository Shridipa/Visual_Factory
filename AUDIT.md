# Visual Task Factory — Project Audit

> **Track 02 · Innodata AI Hackathon**  
> Audit Date: 2026-12-04 · Benchmark: `tasks/confirm_v1/` (180 held-out tasks)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Module Architecture](#3-module-architecture)
4. [Dataset Specification](#4-dataset-specification)
5. [Independent Ground-Truth Verification](#5-independent-ground-truth-verification)
6. [Evaluation Pipeline](#6-evaluation-pipeline)
7. [M3.11 — Neuro-Symbolic Pipeline](#7-m311--neuro-symbolic-pipeline)
8. [M4 Multi-Model Benchmark](#8-m4-multi-model-benchmark)
9. [Benchmark Figures](#9-benchmark-figures)
10. [Failure Analysis](#10-failure-analysis)
11. [Knob Sensitivity Analysis](#11-knob-sensitivity-analysis)
12. [Key Scientific Findings](#12-key-scientific-findings)
13. [Honest Limitations](#13-honest-limitations)
14. [CLI Reference](#14-cli-reference)
15. [Validation Gates](#15-validation-gates)
16. [Evaluation Criteria Mapping](#16-evaluation-criteria-mapping)
17. [Mutation Testing & Validation Log](#17-mutation-testing--validation-log)
18. [Tools, Models & AI Agents Declared](#18-tools-models--ai-agents-declared)

---

## 1. Project Overview

**Visual Task Factory** is a fully automated benchmark system for evaluating multimodal AI on constrained spatial reasoning over synthetic floor-plan diagrams.

**Core value proposition:**
- Parametric synthesis of floor-plan images, natural-language questions, and verifiably correct reference answers.
- Reference answers are computed by a **formal NetworkX solver**, completely independent of every evaluated VLM.
- Zero leakage: models receive only the rendered PNG and a natural-language question.
- Six structurally distinct reasoning tasks × three difficulty tiers × deterministic seeding.

**Why floor-plan errors matter in production:**

| Error Type | Real-World Consequence |
|---|---|
| Missed blocked corridor | Routes occupants toward an impassable hazard |
| Reversed one-way door | Sends agent through an exit-only turnstile |
| Missed critical bottleneck | Underestimates single-point-of-failure evacuation risk |
| Skipped stairwell | Breaks multi-floor egress planning |

---

## 2. Repository Structure

```
Visual_Factory/
├── factory/              Parametric generator, renderers, solvers, validators
│   ├── spec.py           SceneSpec pydantic model — single source of truth
│   ├── layout.py         Procedural room-graph layout
│   ├── render.py         SVG-to-PNG vector renderer
│   ├── solvers.py        NetworkX primary solver (BFS, Dijkstra, edge-cut)
│   ├── solvers_alt.py    Alternate BFS cross-check solver
│   ├── dataset.py        Dataset generation, loading, SHA-256 verification
│   ├── difficulty.py     Knob profiles (d1 → d3)
│   ├── templates.py      Question / answer text templates
│   ├── validate_ml.py    ML-layer validation (leakage, referents, concepts)
│   └── generators.py     Per-task generators (T1–T6)
│
├── eval/                 Blinded evaluation harness — 6 files
│   ├── __init__.py       Lazy __getattr__ package facade
│   ├── core.py           Prompts, parser, scoring, stats, shared utilities
│   ├── clients.py        Cache + Gemini / OpenRouter / Ollama clients
│   ├── run_eval.py       Main evaluation loop & CLI
│   ├── m311.py           M3.11 ROI perception, integrity gate, graph solver
│   └── benchmark.py      M4 multi-model benchmark, analysis, demo
│
├── tasks/
│   ├── pilot_v2/         180 dev tasks (frozen, SHA-256 verified)
│   └── confirm_v1/       180 held-out confirmation tasks (never regenerated)
│
├── results/
│   ├── m3_11/                 M3.11 final pipeline (178/180 confirm, 180/180 dev)
│   └── m4_multi_model/        Multi-model benchmark: figures, analysis, M4_REPORT.md
│
├── configs/              Difficulty knob profiles
├── tests/                Automated pytest regression & integration suite
├── app.py                Interactive 5-tab Streamlit web app (studio, M4 explorer, M3.11 X-ray, tests)
├── .streamlit/           Headless server & UI theme configuration
├── Dockerfile            Python 3.10-slim containerized benchmark environment
├── .dockerignore         Container build context exclusions
├── .env.example          API key & local Ollama endpoint template
├── .gitignore            Secret, cache, and demo output exclusions
├── AUDIT.md              Project architecture, benchmark audit & CLI reference
├── README.md             Quick-start guide
├── REPORT.md             Executive evaluation report
└── requirements.txt      Minimum tested package dependencies
```

---

## 3. Module Architecture

### `factory/` — Parametric Scene Generator

```
SceneSpec (spec.py)
  └─ FloorPlan: index, label, grid_width, grid_height
  └─ Room[]: id, label, floor, x0/y0/x1/y1
  └─ Door[]: id, floor, kind(internal|exit|stair), a_room, b_room,
             state(open|blocked), direction(both|a_to_b|b_to_a), anchor
  └─ Distractor[]: id, label, room_id, anchor
  └─ task_type, query{}, answer, difficulty, seed, entry_room
```

**Generation pipeline:**

```mermaid
flowchart LR
    A["difficulty.py\nKnob Profile (d1–d3)"] --> B["layout.py\nRoom + Graph Layout"]
    B --> C["generators.py\nPer-Task Generator"]
    C --> D["spec.py\nSceneSpec Validation"]
    D --> E["solvers.py\nNetworkX Reference Answer"]
    E --> F["solvers_alt.py\nAlt BFS Cross-Check"]
    F --> G["render.py\nPNG Renderer"]
    G --> H["dataset.py\nSHA-256 Lock + tasks.jsonl"]
    H --> I["validate_ml.py\nLeakage / Referent Gates"]
```

**Key invariants enforced by `spec.py`:**
- Every drawn door → valid graph connection; every connection → visual representation
- Rooms on different floors are connected **only** through explicit stair doors
- Distractor IDs/labels must not collide with `D#`, `E#`, `S#` namespace
- Anchor points of internal doors must lie on the shared wall

### `eval/` — Blinded Evaluation Harness (6 files, 2,262 lines)

| File | Lines | SLOC | Responsibility |
|---|---:|---:|---|
| `__init__.py` | 56 | 51 | Lazy `__getattr__` facade |
| `core.py` | 277 | 229 | `BlindedTask`, prompts, regex answer parser, scoring, McNemar, utils |
| `clients.py` | 380 | 326 | `PredictionCache`, `GeminiEvaluator`, `OllamaEvaluator`, `OpenRouterEvaluator` |
| `run_eval.py` | 198 | 178 | Main eval loop, `--provider` routing, `--one-per-type`, `--stratified-18` |
| `m311.py` | 824 | 747 | M3.11 doorway ROI channels, integrity gate, graph solver, pipeline runner |
| `benchmark.py` | 527 | 481 | M4 stratified selection, multi-model dispatch, knob analysis, figures, demo |

### Dependency DAG

```mermaid
flowchart LR
    core --> clients
    clients --> run_eval
    run_eval --> m311
    m311 --> benchmark
```

**Acyclic:** No circular imports. Each layer imports only from layers to its left.

**Shared utilities in `core.py`:**

| Utility | Description |
|---|---|
| `sha256_bytes(b)` | SHA-256 hex of raw bytes |
| `sha256_file(p)` | SHA-256 hex of a file path |
| `load_jsonl(p)` | Stream-parse JSONL |
| `write_json(p, obj)` | Atomic JSON write |
| `wilson_ci(k, n)` | Wilson score 95% confidence interval |
| `prf1(tp, fp, fn)` | Precision / recall / F1 |
| `percentile(vals, p)` | Sorted percentile |
| `exact_mcnemar_test(a, b)` | Exact two-sided binomial McNemar test |
| `encode_png_bytes(path)` | Base64-encode PNG for API |
| `norm_room_label(s)` | Normalise room label string |

---

## 4. Dataset Specification

### SceneSpec Data Model

```
SceneSpec
 ├── spec_version: "1.0.0"
 ├── generator_version: "2.0.0"
 ├── seed: int
 ├── difficulty: 1 | 2 | 3
 ├── task_type: TaskType
 ├── entry_room: str
 ├── floors: list[FloorPlan]        1–3 floors, grid 24×18 → 36×26 cells
 ├── rooms: list[Room]              5–13 rooms, labeled A–M
 ├── doors: list[Door]              internal | exit (E#) | stair (S#)
 ├── distractors: list[Distractor]  desk-like D# objects inside rooms
 ├── query: dict                    task-type-specific query params
 └── answer: int | str              reference answer (NetworkX-computed)
```

### Task Families & Difficulty Knobs

| Task Type | Visual Skill Tested | Answer Type | d1 → d3 Progression |
|---|---|---|---|
| `shortest_route` | Min-door egress avoiding blocked doors | `int` | Rooms: 5→9→13, blocked doors: 0→1→2 |
| `blocked_door` | Does closing a door force longer route? | `Yes`/`No` | Shortcut traps increase |
| `critical_door` | Count/name single-point-of-failure cut doors | `int`/`D#` | More doors, more floors |
| `reachable_rooms` | BFS reachability within k transitions | `int` | k horizon shrinks relative to room count |
| `one_way_doors` | Directed egress obeying arrows (−1 if unreachable) | `int` | One-way arrows + unreachable routes |
| `multi_floor` | Shortest egress across stairwell-connected floors | `int` | Floor count 1→2→3 |

**Scene knobs per difficulty:**

| Knob | d1 | d2 | d3 |
|---|---|---|---|
| `rooms` | 5 | 9 | 13 |
| `floors` | 1 | 1–2 | 1–3 |
| `blocked_doors` | 0 | 1 | 2 |
| `one_way` | 0 | 1 | 2 |
| `distractors` | 1 | 3 | 5 |
| `contrast` | 1.0 | 0.95 | 0.90 |
| `label_noise` | 0.0 | 0.25 | 0.50 |

### Datasets

| Dataset | Purpose | Tasks | Status |
|---|---|---|---|
| `tasks/pilot_v2/` | Dev / debugging | 180 | SHA-256 `873cb5b2…` frozen |
| `tasks/confirm_v1/` | Held-out benchmark | 180 | Frozen; never regenerated |

Both: **6 task types × 3 difficulties × 10 seeds = 180 tasks**. Zero image overlap verified (SHA-256, 0 duplicates).

---

## 5. Independent Ground-Truth Verification

```mermaid
flowchart TD
    A["SceneSpec\n(floor-plan graph)"] --> B["factory/solvers.py\nNetworkX Primary Solver"]
    A --> C["factory/solvers_alt.py\nAlt BFS Solver"]
    B --> D{Agree?}
    C --> D
    D -- Yes --> E["Reference Answer\nlocked into tasks.jsonl"]
    D -- No --> F["Generation REJECTED\n(solver disagreement)"]
    E --> G["VLM Evaluation\n(BlindedTask only)"]
    E --> H["NetworkX Dispatch\n(M3.11 integrity gate)"]
```

| Task | Primary Algorithm |
|---|---|
| `shortest_route` | `networkx.shortest_path_length` on directed door graph |
| `blocked_door` | Re-run shortest path with target door removed |
| `critical_door` | Edge-cut criticality check (`critical_doors()`) |
| `reachable_rooms` | BFS within k hops (`reachable_within()`) |
| `one_way_doors` | Directed shortest path respecting `a_to_b`/`b_to_a` edges |
| `multi_floor` | Dijkstra across floor layers via stair connectors |

---

## 6. Evaluation Pipeline

### Blinded Task Contract

```python
@dataclass(frozen=True)
class BlindedTask:
    id: str
    task_type: str
    difficulty: int
    image_path: Path       # PNG path
    image_sha256: str      # integrity check
    question: str          # natural-language prompt
    answer_type: str       # "int" | "str"
```

Models receive **only** `image_path` + `question` + `SYSTEM_INSTRUCTION`. They never see `SceneSpec`, reference answers, or metadata.

**System instruction:**
> *"You are evaluating a floor-plan evacuation diagram. Read the diagram, its legend, room labels, door labels (D#), exits (E#), staircases (S#), blocked doors, and one-way arrows carefully. Follow the exact output format requested in the question."*

### Model Clients

| Provider | Class | Auth | Key Params |
|---|---|---|---|
| Gemini API | `GeminiEvaluator` | `GEMINI_API_KEY` env | `thinking_level`, `temperature`, `seed` |
| Ollama | `OllamaEvaluator` | Local HTTP (loopback-enforced) | `temperature=0.0`, `seed=42`, `logprobs=True` |
| OpenRouter | `OpenRouterEvaluator` | `OPENROUTER_API_KEY` env | `reasoning_enabled`, `reasoning_max_tokens` |

**Cache key schema (SHA-256 of):**
```
{provider}|{condition}|{task_id}|{image_sha256}|{prompt_hash}|{model}|{thinking_level}|{reasoning_enabled}|{reasoning_max_tokens}|{max_output_tokens}|{extra_config}
```

### Answer Parser Cascade

```
1. _FINAL_INT_RE     → "Final answer: N" or "Answer: N"
2. _ANY_INT_RE       → first integer in response
3. _FINAL_YN_RE      → "Final answer: Yes/No"
4. _ANY_YN_RE        → first "yes" or "no"
5. _FINAL_DOOR_RE    → "Final answer: D3"
6. _ANY_DOOR_RE      → first "D\d+" token
   → None (parse failure)
```

**Scoring:**
- `accuracy_over_planned` = correct / total tasks submitted
- `accuracy_over_parsed` = correct / successfully parsed tasks
- Wilson 95% CIs reported for every arm

---

## 7. M3.11 — Neuro-Symbolic Pipeline

The breakthrough architecture achieving **98.89% on the held-out 180-task `confirm_v1` benchmark** (vs 28.33% direct VLM, same weights).

### Doorway ROI Channels

Each doorway is decomposed into four **separated visual crops**, each queried independently:

```mermaid
flowchart LR
    IMG["Full Floor-Plan PNG"] --> ROI["ROI Extractor\n(segment_floor_panels +\nextract_panel_rois_m38b)"]
    ROI --> A["Channel A\n64×64 wall-gap geometry\nbadge masked · LANCZOS 3×"]
    ROI --> B["Channel B\nbadge pill box\nLANCZOS 3× · 'D#' label"]
    ROI --> C["Channel C\n36×36 blocked state\nbadge masked · LANCZOS 4×"]
    ROI --> D["Channel D\n64×64 one-way arrow\nbadge masked · LANCZOS 3×"]
    A --> E["wall_orientation +\npixel evidence"]
    B --> F["JSON: {door_id, uncertain}"]
    C --> G["JSON: {blocked_state: open|blocked|uncertain}"]
    D --> H["JSON: {direction: a_to_b|b_to_a|none|uncertain}"]
    E & F & G & H --> GATE["Integrity Gate\ndispatch_solver_with_integrity_gate"]
    GATE --> NX["NetworkX Solver"]
    NX --> ANS["Final Answer"]
```

### Integrity Gate

```
Stage 1: JSON → Schema validation (all channels parse)
Stage 2: Structural validation (all doors present, IDs unique)
Stage 3: Graph integrity (no self-loops, stair connectivity valid)
Stage 4: solver_executed flag — False → abstain (answer = None)
```

### ROI Interpolation Ablation (`pilot_v2`, n=169 doors)

| Method | Door ID Acc | Blocked F1 | One-Way F1 |
|---|---|---|---|
| `nearest_3x` | 1.0000 | 0.7387 | 0.9804 |
| `bicubic_3x` | 1.0000 | **1.0000** | 0.9804 |
| `lanczos_3x` | 1.0000 | **1.0000** | 0.9804 |
| `separated_roi_evidence_gated` | 1.0000 | **1.0000** | **1.0000** |

`nearest_3x` causes 28 horizontal-D3 false-positive blocked predictions. Separated ROI channels fix both blocked and one-way F1 to 1.0000.

### Repeatability Regimes (14 hard failure cases)

| Config | Answer Rep. | Graph Rep. | Door State | Direction | Crop Diffs |
|---|---|---|---|---|---|
| `baseline_default` | 14/14 | 9/14 | 13/14 | 9/14 | 19 |
| `temperature_0` | 14/14 | 13/14 | 13/14 | 14/14 | 1 |
| `temp0_plus_seed` | 14/14 | 13/14 | 13/14 | 14/14 | 1 |
| **`m311_separated_roi_temp0_seed42`** | **14/14** | **14/14** | **14/14** | **14/14** | **0** |

Separated ROI + `temperature=0.0` + `seed=42` → **perfect graph-level repeatability**.

### M3.11 Results Summary

| Dataset | Strict E2E Accuracy | Door ID F1 | Blocked F1 | One-Way F1 |
|---|---|---|---|---|
| `pilot_v2` (dev, n=180) | **100.00%** (180/180) | 1.0000 | 1.0000 | 1.0000 |
| `confirm_v1` (held-out, n=180) | **98.89%** (178/180) | 0.9985 | 1.0000 | 0.9784 |

---

## 8. M4 Multi-Model Benchmark

All evaluations on **`tasks/confirm_v1/`** (held-out). All use `temperature=0.0`, `seed=42`, identical `SYSTEM_INSTRUCTION`.

### Stratified 18 — All Arms

`stratified_18` = 1 task per (task_type × difficulty) cell = **18 tasks**, balanced across all 6 types and 3 difficulty levels.

| Model | Condition | Correct/N | Accuracy | Wilson 95% CI | Parse Fail | Mean Lat |
|---|---|---|---|---|---|---|
| qwen3-vl:4b-instruct | question_only (blind) | 7/18 | **38.89%** | [20.3%, 61.4%] | 0 | 155 ms |
| qwen3-vl:4b-instruct | image_question | 5/18 | **27.78%** | [12.5%, 50.9%] | 0 | 1,674 ms |
| gemini-2.5-flash | image_question | 5/18 | **27.78%** | [12.5%, 50.9%] | 2 | 13,851 ms |
| gemini-3.5-flash-lite | thinking_level=LOW | 11/18 | **61.11%** | [38.6%, 79.7%] | 0 | 4,788 ms |
| **M3.11** (qwen3-vl:4b) | neuro-symbolic | 18/18 | **100.00%** | [82.4%, 100.0%] | 0 | 52,982 ms |

### Full 180 Comparison

| Model | Condition | Correct/N | Accuracy | Wilson 95% CI |
|---|---|---|---|---|
| qwen3-vl:4b-instruct | question_only (blind) | 57/180 | **31.67%** | [25.3%, 38.8%] |
| qwen3-vl:4b-instruct | image_question | 51/180 | **28.33%** | [22.3%, 35.3%] |
| **M3.11** (qwen3-vl:4b) | neuro-symbolic | 178/180 | **98.89%** | [96.0%, 99.7%] |

### Quota-Capped Cloud Runs

Gemini Free Tier: 20 RPD per model. Partial runs before `HTTP 429`:

| Model | Completed | Correct | Accuracy |
|---|---|---|---|
| gemini-3.5-flash (54_iq) | 13/54 | 5 | 38.46% |
| gemini-3-flash (54) | 7/54 | 5 | 71.43% |

Models unavailable: `gemini-3.1-pro-preview` (limit=0), `gemini-2.5-pro` / `gemini-2.5-flash-lite` (404), `gemini-3.8-flash` (504), `gemini-3.7-flash` (503).

### McNemar Statistical Tests

Paired exact McNemar (corrected, two-sided) on matched `stratified_18` tasks:

| Comparison | Delta | Discordant (a / b) | p-value | Sig? |
|---|---|---|---|---|
| gemini-3.5-lite vs qwen3-vl | +33.33 pp | 7 / 1 | 0.0703 | trend |
| gemini-3.5-lite vs gemini-2.5-flash | +33.33 pp | 6 / 0 | **0.0313** | ✓ |
| gemini-2.5-flash vs qwen3-vl | +0.00 pp | 1 / 1 | 1.000 | ✗ |
| M3.11 vs gemini-3.5-lite | +38.89 pp | 7 / 0 | **0.0156** | ✓ |
| M3.11 vs gemini-2.5-flash | +72.22 pp | 13 / 0 | **0.000244** | ✓✓ |
| M3.11 vs qwen3-vl direct (n=180) | +70.56 pp | 128 / 1 | **0.0** | ✓✓✓ |

### Repeatability

**qwen3-vl:4b-instruct**, `temperature=0.0`, `seed=42`, two independent runs (n=54):

| Metric | Result |
|---|---|
| Raw exact string match | **100.00%** (54/54) |
| Parsed answer match | **100.00%** (54/54) |
| Correctness flips | **0** |

---

## 9. Benchmark Figures

All figures in `results/m4_multi_model/figures/`.

### Figure 1 — Model Comparison

Paired bar chart: stratified-18 vs full n=180 accuracies with Wilson 95% CIs. Demonstrates the **70.56 pp gap** between direct VLM and M3.11.

![Figure 1: Model Comparison](results/m4_multi_model/figures/fig1_model_comparison.png)

---

### Figure 2 — Task × Difficulty Heatmap

6 task types × 3 difficulties heatmap per arm. M3.11 ≥96.7% across all cells. qwen3-vl direct: 20–35% regardless of task or difficulty.

![Figure 2: Task Difficulty Heatmap](results/m4_multi_model/figures/fig2_task_difficulty_heatmap.png)

---

### Figure 3 — Knob Degradation Curves

6-panel accuracy vs. knob value (difficulty, floors, blocked_doors, one_way, room_count, route_length) per arm.

![Figure 3: Knob Degradation](results/m4_multi_model/figures/fig3_knob_degradation.png)

---

### Figure 4 — Failure Diagnosis

Failure signature breakdown per arm (n=157 diagnosed errors) + Run 1 vs Run 2 repeatability scatter.

![Figure 4: Failure Diagnosis](results/m4_multi_model/figures/fig4_failure_diagnosis.png)

---

### Figure 5 — Case Studies

Three annotated case-study floor-plan images: direct VLM prediction vs. M3.11 answer vs. reference answer. SHA-256 verified.

![Figure 5: Case Studies](results/m4_multi_model/figures/fig5_case_studies.png)

---

## 10. Failure Analysis

### Failure Taxonomy (n=157 diagnosed errors)

| Category | Root Cause |
|---|---|
| `off_by_one_counting` | VLM stops inside the exit room, misses the exterior `E1` door transition |
| `other_spatial_reasoning` | General multi-hop BFS failure in model weights |
| `output_format_error` | Response not parseable as int / yes_no / D# |
| `multi_floor_connectivity` | Stair transitions across floors missed or doubled |
| `oneway_reversal_trap` | One-way door traversed in wrong direction |
| `blocked_door_trap` | Red-X marking missed in holistic image read |

### Failure Counts by Model

| Model | Total | off\_by\_one | spatial | format | multi\_floor | oneway | blocked |
|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite (n=18) | 7 | **5 (71.4%)** | 1 | 0 | 0 | 1 | 0 |
| gemini-2.5-flash (n=18) | 13 | 4 (30.8%) | 4 | 2 | 2 | 1 | 0 |
| gemini-3.5-flash (n=13) | 8 | **7 (87.5%)** | 1 | 0 | 0 | 0 | 0 |
| qwen3-vl:4b IQ (n=180) | 129 | 50 (38.8%) | 60 | 0 | 9 | 8 | 2 |

### Per-Task-Type Accuracy (`confirm_v1`)

| Task Type | qwen3-vl IQ (`n=30`) | gemini-2.5-flash (`n=3`) | gemini-3.5-lite (`n=3`) | M3.11 (`n=30`) |
|---|---:|---:|---:|---:|
| `blocked_door` | 56.67% (17/30) | **100.0%** (3/3) | **100.0%** (3/3) | 96.67% (29/30) |
| `critical_door` | 26.67% (8/30) | 0.0% (0/3) | **100.0%** (3/3) | **100.0%** (30/30) |
| `multi_floor` | 23.33% (7/30) | 0.0% (0/3) | 66.7% (2/3) | **100.0%** (30/30) |
| `one_way_doors` | 23.33% (7/30) | 0.0% (0/3) | 0.0% (0/3) | 96.67% (29/30) |
| `reachable_rooms` | 20.00% (6/30) | 66.7% (2/3) | 66.7% (2/3) | **100.0%** (30/30) |
| `shortest_route` | 20.00% (6/30) | 0.0% (0/3) | 33.3% (1/3) | **100.0%** (30/30) |

---

## 11. Knob Sensitivity Analysis

Data source: `results/m4_multi_model/analysis/knob_sensitivity.csv`

### Difficulty

| d | qwen3-vl IQ | gemini-3.5-lite | M3.11 |
|---|---|---|---|
| 1 | 25.0% (n=60) | 50.0% (n=6) | **100.0%** (n=60) |
| 2 | 26.7% (n=60) | 83.3% (n=6) | **100.0%** (n=60) |
| 3 | 33.3% (n=60) | 50.0% (n=6) | **96.7%** (n=60) |

qwen3-vl shows no meaningful degradation with difficulty — near-chance across all levels. M3.11 drops 3.3 pp only at d3 (2 errors).

### Floors

| Floors | qwen3-vl IQ | gemini-3.5-lite | M3.11 |
|---|---|---|---|
| 1 | 29.3% (n=150) | 60.0% (n=15) | **98.7%** (n=150) |
| 2 | 10.0% (n=20) | 50.0% (n=2) | **100.0%** (n=20) |
| 3 | 50.0% (n=10) | 100.0% (n=1) | **100.0%** (n=10) |

Multi-floor degrades qwen3-vl to 10% at 2 floors. M3.11 is floor-invariant.

### Blocked Doors

| Blocked | qwen3-vl IQ | gemini-3.5-lite | M3.11 |
|---|---|---|---|
| 0 | 26.7% (n=90) | 55.6% (n=9) | **100.0%** (n=90) |
| 1 | 26.7% (n=60) | 83.3% (n=6) | **98.3%** (n=60) |
| 2 | 36.7% (n=30) | 33.3% (n=3) | **96.7%** (n=30) |

### One-Way Doors

| One-way | qwen3-vl IQ | gemini-3.5-lite | M3.11 |
|---|---|---|---|
| 0 | 28.0% (n=150) | 66.7% (n=15) | **99.3%** (n=150) |
| 1 | 35.0% (n=20) | 50.0% (n=2) | **100.0%** (n=20) |
| 2 | 20.0% (n=10) | 0.0% (n=1) | **90.0%** (n=10) |

Both Gemini and qwen3-vl collapse on `one_way=2`. M3.11 maintains 90.0%.

### Shortcut Traps

| Trap | qwen3-vl IQ | gemini-3.5-lite | M3.11 |
|---|---|---|---|
| `blocked_shortcut_trap=False` | 22.6% (n=106) | 36.4% (n=11) | **99.1%** (n=106) |
| `blocked_shortcut_trap=True` | 36.5% (n=74) | 100.0% (n=7) | **98.7%** (n=74) |
| `oneway_shortcut_trap=False` | 21.3% (n=89) | 50.0% (n=8) | **100.0%** (n=89) |
| `oneway_shortcut_trap=True` | 35.2% (n=91) | 70.0% (n=10) | **97.8%** (n=91) |

### Route Length

| Route Bucket | qwen3-vl IQ | M3.11 |
|---|---|---|
| 1–3 doors | 34.9% (n=63) | **98.4%** (n=63) |
| 4–5 doors | 28.8% (n=73) | **100.0%** (n=73) |
| 6+ doors | 25.0% (n=32) | **100.0%** (n=32) |
| unreachable (−1) | **0.0%** (n=12) | 91.7% (n=12) |

qwen3-vl scores 0% on unreachable routes — it never outputs −1 from visual evidence.

---

## 12. Key Scientific Findings

### Finding 1 — Holistic Reasoning Bottleneck (+70.56 pp)

The **same qwen3-vl:4b-instruct weights** achieve:
- `28.33%` answering directly from the whole image
- `31.67%` without the image at all (question-only blind prior)
- `98.89%` when decomposed into symbol extraction + NetworkX solving (M3.11)

Small VLMs fail not because symbols are illegible, but because they cannot reliably execute multi-hop constrained BFS in weights alone. The bottleneck is **spatial reasoning, not perception**.

### Finding 2 — Off-by-One Exit Door Counting

Dominant error mode across all evaluated Gemini models:
- `gemini-3.5-flash-lite`: 5/7 errors (71.4%) are off-by-one
- `gemini-3.5-flash`: 7/8 errors (87.5%) are off-by-one

CoT traces show models correctly trace room-to-room interior doors, then stop **inside the exit room** instead of counting the exterior `E1` door itself.

### Finding 3 — One-Way Arrow Collapse

| Model | one_way_doors Accuracy |
|---|---|
| gemini-2.5-flash | 0% (0/3) |
| gemini-3.5-flash-lite | 0% (0/3) |
| qwen3-vl:4b-instruct | 23.3% (7/30) |
| **M3.11** | **96.7%** (29/30) |

Directional arrows are visually present but holistic VLMs consistently fail to integrate them into route planning.

### Finding 4 — Blind Prior Collapse

Without the image, qwen3-vl defaults to common priors (`3`: 44×, `-1`: 30×, `0`: 27×) — accidentally scoring **100% on unreachable routes** (always outputs −1), while qwen3-vl **with** the image scores **0%** on unreachable and 25% on 6+ door routes. The blind QO control is a necessary anti-leakage check.

---

## 13. Honest Limitations

| Limitation | Detail |
|---|---|
| Free-Tier API Quotas (20 RPD) | Gemini cloud comparisons complete on stratified-18 (n=18); 54-task expansions hit HTTP 429. Full 180-task only for qwen3-vl and M3.11. |
| Synthetic Vector Domain | Images are clean axis-aligned vector floor plans, not scanned architectural blueprints. `rotation` fixed at 0 across all 180 tasks. |
| Knob Covariance | `contrast`, `label_noise`, and `distractors` covary 1:1 with `difficulty` in `confirm_v1`; isolated knob experiments require custom dataset generation. |
| M3.11 Latency | Mean 51 s/task (Ollama local); unsuitable for production latency budgets without distillation. |
| Failure Diagnosis | Deterministic structural signatures; CoT snippets cover a 60-sample subset, not all 157 errors. |

---

## 14. CLI Reference

```bash
# Launch interactive 5-tab Streamlit web app
streamlit run app.py

# Instant demo — 3 tasks, SHA-256 verified, case-study figure
python -m eval.benchmark demo --render-figure
python -m eval.benchmark demo --live-ollama

# Recompute all M4 tables, knob curves, figures offline
python -m eval.benchmark analyze

# Run blinded evaluation (Ollama)
python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_qwen \
    --provider ollama --model qwen3-vl:4b-instruct \
    --temperature 0.0 --seed 42 --one-per-type

# Run blinded evaluation (Gemini API)
python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_gemini \
    --provider gemini --model gemini-3.5-flash-lite \
    --thinking-level LOW --temperature 0.0 --seed 42 --one-per-type

# M3.11 neuro-symbolic pipeline
python -m eval.m311 --dataset tasks/confirm_v1 --out results/m3_11/confirm_predictions.jsonl

# M4 benchmark management
python -m eval.benchmark select     # generate stratified selections
python -m eval.benchmark run-local  # run Ollama arms
python -m eval.benchmark run-cloud  # run Gemini arms
```

### Live & Automated Verification Status (Post-Refactor)

| Check | Result |
|---|---|
| `python -m pytest -q` | **180 passed** in `128.03s` (`0` failed, `0` skipped) |
| `python -m pytest -q tests/test_eval.py -k mutation` | **6/6 mutants killed** (`mutation_score = 1.0`) |
| `ruff check factory eval tests` | **All checks passed!** (`0` errors, `0` comments in `factory/` & `eval/`) |
| `verify_dataset("tasks/pilot_v2")` & `verify_dataset("tasks/confirm_v1")` | **180/180** and **180/180** verified (`ok: true`, `0` problems) |
| `eval.benchmark demo --render-figure` | `3/3` SHA-256 & NetworkX verified (`5`, `4`, `7`); rendered `fig5_case_studies.png` |
| `eval.benchmark analyze` | Exact SHA-256 parity across `M4_REPORT.md` and CSV deliverables; figures regenerated cleanly |

---

## 15. Validation Gates

| Gate | Layer | What is Checked |
|---|---|---|
| L0 | `spec.py` | Pydantic schema: all required fields, type constraints, ID uniqueness |
| L1 | `spec.py` | Geometric: anchor points on shared walls, no room overlap, margin clearance |
| L2 | `dataset.py` | Solver agreement: primary (NetworkX) vs alt (BFS) answers must match |
| L3 | `dataset.py` | SHA-256 lock: `verify_dataset()` validates PNG and `tasks.jsonl` hashes before evaluation |
| L4 | `validate_ml.py` | ML safety: no answer leakage in question text, referent validity, concept requirements |
| L5 | `m311.py` | Perception integrity gate: extracted graph passes JSON → schema → structural → integrity before solver dispatch |
| L6 | `run_eval.py` / `clients.py` | Blinded contract & cache isolation: only `BlindedTask` PNG + question reach models; loopbacks enforced for Ollama |

---

## 16. Evaluation Criteria Mapping

| Criterion | Weight | Evidence |
|---|---|---|
| **Working implementation & repeatability** | 25% | End-to-end pipeline runs (`n=180`); `temperature=0.0, seed=42` → 100% exact match (`54/54`); `180/180` automated tests + `6/6` mutation tests verified |
| **Validity & validation evidence** | 25% | 7-layer validation gates; dual solver cross-check (NetworkX + BFS); SHA-256-locked datasets (`180/180` dev + `180/180` held-out); `6/6` mutation score `1.0`; M3.11 integrity gate abstention |
| **Meaningful variation** | 20% | 6 structurally distinct task families × 3 difficulty tiers; 10 visual/topological knobs; `stratified_18` balanced selection; Figure 2 heatmap; Figure 3 degradation curves |
| **Original approach & engineering judgement** | 15% | M3.11 neuro-symbolic decomposition (+70.56 pp over direct VLM); separated ROI channels vs. holistic read; forensic audit discipline; honest limitations; 6-file `eval/` (`2,262` lines) & 11-file `factory/` (`2,923` lines, zero comments) |
| **Practical impact & communication** | 15% | Emergency-egress motivation; `demo --render-figure` & `--live-ollama` live pipeline; Figure 5 case studies; `REPORT.md` executive summary; `AUDIT.md` full technical audit |

---

## 17. Mutation Testing & Validation Log

### Mutation Suite (`tests/test_eval.py`)

Command: `python -m pytest -q tests/test_eval.py -k mutation` (also executed inside `python -m pytest -q`)

| Mutant | Defect Injected | Baseline | Killed? | Gate / Check Triggered |
|---|---|---|---|---|
| `solver_disagreement` | Perturb primary solver output (`+1`) vs. alternate BFS | Pass | **Yes** | Gate 2 `independent_solvers_agree` |
| `erased_door_badge` | Overwrite internal door `D1` pill badge pixels in PNG | Pass | **Yes** | `verify_rendered_evidence` (`missing_door_badge_pixels`) |
| `erased_blocked_red_x` | Erase red `X` pixels on blocked doorway `D3` | Pass | **Yes** | `verify_rendered_evidence` (`missing_blocked_indicator_pixels`) |
| `erased_oneway_arrow` | Erase destination blue arrow pixels on one-way doorway `D3` | Pass | **Yes** | `verify_rendered_evidence` (`missing_or_misdirected_one_way_arrow`) |
| `prompt_answer_leakage` | Inject ground-truth answer into natural-language prompt | Pass | **Yes** | Gate 3 `no_answer_leakage` |
| `m311_corrupt_graph_and_ref` | Inject self-loop (`endpoint_b = A`) and invalid `D99` target | Pass | **Yes** | `invalid_graph_blocked`, `invalid_blocked_door_reference` (`solver_executed=False`) |

**Result:** `6 / 6` mutants killed (`mutation_score = 1.0`).

### Documented Validation Log & Engineering Fixes

- **M3.9 → M3.11 Perception & Integrity Fixes:** Separated doorway crops (`badge_crop`, masked `36×36` `4×` LANCZOS `blocked_crop`, masked `64×64` `3×` LANCZOS `arrow_crop`) eliminated `28` horizontal-`D3` false-positive blocked predictions; mandatory graph integrity gate blocked unsafe solves and improved `pilot_v2` strict E2E accuracy from `163/180` (`90.56%`) to `180/180` (`100.00%`) and `confirm_v1` to `178/180` (`98.89%`).
- **Determinism & Replay Locks:** Fixed `temperature=0.0, seed=42` decoding reduced crop diffs to `0` (`14/14` repeatability suite; `54/54 = 100.00%` exact direct-VLM repeatability across Run 1 vs Run 2).
- **Latest Repository Verification Snapshot (2026-12-05):**
  - `ruff check factory eval tests` → `All checks passed!`
  - `python -m pytest -q tests/test_eval.py -k mutation` → `1 passed` (`6/6` mutants killed, `mutation_score = 1.0`)
  - `python -m pytest -q` → `180 passed in 128.03s` (`tests/test_factory.py` + `tests/test_eval.py`)
  - `verify_dataset("tasks/pilot_v2")` & `verify_dataset("tasks/confirm_v1")` → `180/180` & `180/180` (`ok: true`)
  - `python -m eval.benchmark demo --render-figure` → `3/3` hashes & live NetworkX verified; `results/m4_multi_model/figures/fig5_case_studies.png`
  - *Note:* Docker build (`Dockerfile`) has not yet been runtime-verified on this Windows host because Docker Engine is not installed locally.

---

## 18. Tools, Models & AI Agents Declared

- **Evaluated Vision-Language Models:** `qwen3-vl:4b-instruct` (local Ollama HTTP API), `gemini-2.5-flash`, `gemini-3.5-flash-lite`, and partial quota-capped runs of `gemini-3.5-flash` and `gemini-3-flash-preview` (Google GenAI SDK).
- **Pipeline & Verification Libraries:** Python `3.10+`, `networkx`, `pillow`, `pydantic`, `httpx`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pytest`, `ruff`, and `google-genai`.
- **AI Coding Assistants Used in Development:** Antigravity (Google DeepMind coding agent used for codebase refactoring, documentation audit, mutation test harness, and Docker/Git packaging) and team coding assistants (`Claude Code` per team workflow).

---

*Full benchmark tables: [`results/m4_multi_model/M4_REPORT.md`](results/m4_multi_model/M4_REPORT.md)*  
*Executive report: [`REPORT.md`](REPORT.md)*  
*M3.11 engineering report: [`results/m3_11/M3_11_REPORT.md`](results/m3_11/M3_11_REPORT.md)*
