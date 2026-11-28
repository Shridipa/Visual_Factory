# M3.11 — Doorway Perception Reliability & Graph Integrity Engineering

## 1. Engineering Fixes Implemented & Verified

- **Model:** `qwen3-vl:4b-instruct` (`84f7ed8042fa7cdb...`, Ollama `0.40.18`, `temperature=0.0`, `seed=42`, `logprobs=True`).
- **M3.11a Separated Doorway Perception:** Decoupled doorway ROI into Channel B (`badge_crop` `D#` pill), Channel C (`blocked_crop` `36x36` 4x LANCZOS gap box, badge masked), Channel A/D (`64x64` symmetric 3x LANCZOS wall gap + adjacent rooms, badge masked), plus explicit `uncertain` abstention and measured pixel evidence.
- **M3.11b Strict Validation Gate:** Enforced JSON -> schema -> structural -> integrity gate before NetworkX solver dispatch (`dispatch_solver_with_integrity_gate`). Invalid graphs are blocked (`solver_executed=False`, `strict_e2e_correct=False`).
- **M3.11c Unconditional One-Way Metrics:** Edge-level TP/FP/FN + 3x4 confusion matrix (`bidirectional`, `a_to_b`, `b_to_a`, `unknown`).
- **M3.11d Controlled Repeatability:** Tested `baseline_default`, `temperature_0`, `fixed_seed`, and `temp0_plus_seed` over M3.10's 14 tasks.

## 2. Development Set Results (`tasks/pilot_v2`, n=180)

- **Strict E2E Valid Accuracy:** `180/180` (**100.00%**, vs M3.9 strictly valid `163/180` = `90.56%`), Wilson 95% CI `[0.9791, 1.0000]`
- **Exact Graph Matches:** `180/180` (**100.00%**, vs M3.9 `127/180` = `70.56%`)
- **Structural & Integrity Valid:** `180/180` | **Solver Executed:** `180/180`
- **Door ID F1:** `1.0000` | **Blocked-Door F1:** `1.0000` (`TP=120, FP=0, FN=0`)
- **Unconditional One-Way P/R/F1:** `P=1.0000, R=1.0000, F1=1.0000` (`TP=70, FP=0, FN=0, reversed=0, dropped=0, bidirectional_FP=0`)
- **Latency:** mean `39985.95 ms`, median `37499.74 ms`, p95 `75682.91 ms` | **External API Cost:** `$0.00`

## 3. Held-Out Confirmation Set (`tasks/confirm_v1`, seed=20261201, n=180)

- **Zero Image Overlap with `pilot_v2`:** Verified `0` duplicates (`180` unique PNGs, `0` parallel internal door pairs).
- **Strict E2E Valid Accuracy:** `178/180` (**98.89%**), Wilson 95% CI `[0.9604, 0.9969]`
- **Exact Graph Matches:** `174/180` (**96.67%**)
- **Structural Valid:** `180/180` | **Solver Executed:** `179/180`
- **Door ID F1:** `0.9985` | **Blocked-Door F1:** `1.0000` (`TP=119, FP=0, FN=0`)
- **Unconditional One-Way P/R/F1:** `P=0.9855, R=0.9714, F1=0.9784` (`TP=68, FP=1, FN=2, reversed=0, dropped=2, bidirectional_FP=0`)
- **Latency:** mean `51524.40 ms`, median `49905.90 ms`, p95 `83481.27 ms` | **External API Cost:** `$0.00`

### Confirmation Breakdown by Task Type & Difficulty

| Slice | Development (`pilot_v2`) | Confirmation (`confirm_v1`) |
| :--- | :---: | :---: |
| `shortest_route` | `30/30` (100.00%) | `30/30` (100.00%) |
| `blocked_door` | `30/30` (100.00%) | `29/30` (96.67%) |
| `critical_door` | `30/30` (100.00%) | `30/30` (100.00%) |
| `reachable_rooms` | `30/30` (100.00%) | `30/30` (100.00%) |
| `one_way_doors` | `30/30` (100.00%) | `29/30` (96.67%) |
| `multi_floor` | `30/30` (100.00%) | `30/30` (100.00%) |
| `difficulty=d1` | `60/60` (100.00%) | `60/60` (100.00%) |
| `difficulty=d2` | `60/60` (100.00%) | `60/60` (100.00%) |
| `difficulty=d3` | `60/60` (100.00%) | `58/60` (96.67%) |

### Relationship Metrics & Unconditional One-Way Confusion Matrix

| Relationship Metric | Development (`pilot_v2`) F1 | Confirmation (`confirm_v1`) F1 |
| :--- | :---: | :---: |
| `room_to_door_adjacency_incidence` | `1.0000` (`3980/3980`) | `0.9957` (`3949/3972`) |
| `door_endpoint_pairs` | `1.0000` (`1990/1990`) | `0.9947` (`1969/1986`) |
| `door_id_to_edge_assignment` | `1.0000` (`1990/1990`) | `0.9929` (`1969/1986`) |
| `stair_to_floor_correspondence` | `1.0000` (`120/120`) | `1.0000` (`120/120`) |
| `cross_floor_connector_pairing` | `1.0000` (`60/60`) | `0.9833` (`59/60`) |

| GT \\ Pred Direction (`confirm_v1`) | `bidirectional` | `a_to_b` | `b_to_a` | `unknown` |
| :--- | :---: | :---: | :---: | :---: |
| `bidirectional` | `1901` | `0` | `0` | `15` |
| `a_to_b` | `0` | `37` | `0` | `1` |
| `b_to_a` | `0` | `0` | `31` | `1` |

### Confirmation Error Diagnostics

- `fp-block-0054` (`blocked_door`, `d3`): GT=`Yes`, Pred=`None`, solver_error=`invalid_blocked_door_reference:D14`
- `fp-oneway-0146` (`one_way_doors`, `d3`): GT=`-1`, Pred=`4`, solver_error=`None`

## 4. Doorway Interpolation & Separated-ROI Comparison (`doorway_roi_comparison.csv`)

| Method | Doors | Door ID Acc | Blocked F1 (FP / Horiz D3 FP) | One-Way P / R / F1 (FP) |
| :--- | :---: | :---: | :---: | :---: |
| `nearest_3x` | `169` | `1.0000` | `0.7387` (`28` / `28`) | `0.9615` / `1.0000` / `0.9804` (`2`) |
| `bicubic_3x` | `169` | `1.0000` | `1.0000` (`0` / `0`) | `0.9615` / `1.0000` / `0.9804` (`2`) |
| `lanczos_3x` | `169` | `1.0000` | `1.0000` (`0` / `0`) | `0.9615` / `1.0000` / `0.9804` (`2`) |
| `original_1x` | `169` | `1.0000` | `1.0000` (`0` / `0`) | `0.9615` / `1.0000` / `0.9804` (`2`) |
| `separated_roi_raw_vlm` | `169` | `1.0000` | `1.0000` (`0` / `0`) | `1.0000` / `1.0000` / `1.0000` (`0`) |
| `separated_roi_evidence_gated` | `169` | `1.0000` | `1.0000` (`0` / `0`) | `1.0000` / `1.0000` / `1.0000` (`0`) |

## 5. Repeatability Across Sampling Regimes (`repeatability_results.json`)

| Config | Answer Repeatability | Exact Graph Repeatability | Door State | Direction | Crop Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_default` | `14/14` | `9/14` | `13/14` | `9/14` | `19` |
| `temperature_0` | `14/14` | `13/14` | `13/14` | `14/14` | `1` |
| `fixed_seed` | `14/14` | `13/14` | `13/14` | `14/14` | `1` |
| `temp0_plus_seed` | `14/14` | `13/14` | `13/14` | `14/14` | `1` |
| `m311_separated_roi_temp0_seed42` | `14/14` | `14/14` | `14/14` | `14/14` | `0` |

## 6. Execution & Reproducibility Commands

```bash
python -m pytest -q tests/test_m311_engineering.py
python -m eval.m311 --dataset tasks/confirm_v1 --out results/m3_11/confirm_predictions.jsonl
```
