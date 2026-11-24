# Handover: ML Member 1 → ML Member 2

You are receiving the task-generation and ground-truth half of Visual Task
Factory. Everything below was run in this repository; numbers are from the
current `tasks/pilot` build.

## 1. What is implemented

| area | status |
| --- | --- |
| Scene specification (Pydantic v2, geometry + query contracts) | done |
| Six generators T1–T6, three difficulties each | done |
| Question templates, two wordings per type/mode | done |
| Primary solver (NetworkX) | done |
| Independent alternative solver (no graph library, brute-force T3) | done |
| Difficulty engine with per-task overrides | done |
| Validation gates 1–5, machine-readable report | done |
| Deterministic PNG renderer + measured readability checks | done |
| Pilot dataset (180 tasks), hashes, reject logs, review queue | done |
| Test suite (143 tests) | done |
| Documentation | done |
| Model evaluation, scoring, statistics | **out of scope — yours** |

## 2. What has actually been tested

Run from the repository root:

```bash
python -m pytest -q                              # 143 passed
python -m factory.dataset --verify --out tasks/pilot
```

Latest results:

* `pytest`: **143 passed** in ~5 s.
* `--verify`: `tasks: 180, verified: 180, problems: [], ok: true` (re-hashes every
  image, re-validates every spec, re-runs both solvers, re-formats every answer).
* Development gate sweep, 18 cells × 6 seeds: **108 / 108** tasks passed all
  gates (used after the final renderer/difficulty changes).
* Pilot build: **180 / 180** valid, **0** rejected slots, **7** discarded
  candidate scenes (see §6), determinism **6 / 6** sampled tasks.
* Gate check counts: gate 1 720/720, gate 2 180/180, gate 3 720/720,
  gate 4 545/545, gate 5 540/540.

Automated validation covers every result above. Independent human review and
adversarial evaluation are a separate evidence category in the benchmark QA
process: the build pre-flags 18 tasks (one per cell) in `review_queue.jsonl`, and
the review and adversarial protocols are documented in `docs/VALIDATION.md`.
Their outcomes are recorded by that process; this handover reports no completed
review or adversarial-evaluation results. No multimodal model has been run
against this data.

## 3. How to regenerate

```bash
python -m pip install -r requirements.txt
python -m factory.dataset --config configs/pilot.json --out tasks/pilot
python -m factory.dataset --verify --out tasks/pilot
```

`configs/pilot.json` fields: `base_seed` (20261124), `per_cell` (10),
`max_attempts_per_task` (60), `task_types`, `difficulties`. Generation is
deterministic: the same seed, config and versions reproduce identical specs,
questions, answers and image bytes.

For a different slice, copy the config and change `base_seed`, `per_cell` or the
type/difficulty lists. Do **not** tune on final-evaluation seeds.

## 4. Dataset layout

```
tasks/pilot/
  tasks.jsonl                 180 records, one JSON object per line
  images/<id>.png             180 rendered floor plans
  scenes/<id>.json            the SceneSpec of each task (pretty-printed)
  rejections.jsonl            slot-level rejections (empty in this build)
  candidate_rejections.jsonl  candidate scenes discarded during generation
  review_queue.jsonl          18 tasks flagged for independent review
  validation_report.json      gates, distributions, difficulty stats, hashes
  manifest.json               counts + artifact hashes, for quick checks
```

Loading:

```python
from factory.dataset import load_tasks, verify_dataset

records = load_tasks("tasks/pilot/tasks.jsonl")
print(records[0]["question"], records[0]["answer"])
image_path = "tasks/pilot/" + records[0]["image"]
summary = verify_dataset("tasks/pilot")     # {"tasks": 180, "ok": True, ...}
```

## 5. Task-record schema

The backend-agreed schema is preserved exactly; five additive fields are marked
below and are safe to ignore.

```json
{
  "id": "fp-route-0001",
  "task_type": "shortest_route",
  "difficulty": 1,
  "seed": 2037578352,
  "image": "images/fp-route-0001.png",
  "image_sha256": "…",
  "question": "What is the minimum number of doors …",
  "answer": "4",
  "answer_type": "int",
  "spec": { "scene_id": "…", "floors": [], "rooms": [], "doors": [], "…": "…" },
  "knobs": { "rooms": 6, "extra_doors": 0, "…": "…" },
  "validation": {
    "gates_passed": [1, 2, 3, 4, 5],
    "gates_failed": [],
    "checks": [ { "gate": 1, "name": "scene_spec_valid", "passed": true, "detail": "" } ],
    "passed": true,
    "review_required": false,
    "reviewer_notes": "",
    "primary_answer": 4,
    "alternative_answer": 4,
    "answer": "4",
    "answer_type": "int"
  },

  "query": { "start_room": "F0-C", "exit_label": "E1" },       // additive
  "answer_semantics": "number of door transitions …; -1 if unreachable", // additive
  "spec_sha256": "…",                                          // additive
  "spec_version": "1.0.0",                                     // additive
  "generator_version": "1.0.0"                                 // additive
}
```

Notes:

* `answer` is always a string in JSON; `answer_type` says how to parse it
  (`int` → integer, `str` → exact token such as `Yes`, `No` or `D5`).
* `id` follows `fp-<prefix>-<seq>`; prefixes are `route`, `block`, `crit`,
  `reach`, `oneway`, `multi`.
* Room ids in `spec` are internal (`F0-C`); questions and answers only ever use
  the rendered label (`Room C`, `Door D3`, `Exit E1`).

## 6. Ground-truth conventions (must match your scoring)

| task type | convention |
| --- | --- |
| shortest_route | doors passed, exit door included; `-1` if unreachable |
| blocked_door | `Yes` = exit still reachable after closing the named door |
| critical_door count | number of interior doors whose single closure disconnects start from exit; `0` is valid |
| critical_door label | door id exactly as printed in the image (`D5`) |
| reachable_rooms | rooms with door-distance `1..N`, **start excluded** |
| one_way_doors | doors passed respecting arrows; `-1` if unreachable |
| multi_floor | connections, each door **and** each staircase counting once |

A staircase is identified by the same `S#` label on both floors; doors are `D#`
and exits `E#`. The legend always states that a door and a staircase each count
as one connection. A person may never "change floors" without an `S#`.

## 7. Distribution of the pilot answers (from `validation_report.json`)

* shortest_route: 2×7, 3×7, 4×10, 5×2, 6×3, 8×1
* blocked_door: `Yes` 25, `No` 5
* critical_door: `0` 21, `2` 4, `D5` 3, `D7` 1, `D9` 1
* reachable_rooms: 1×5, 2×3, 3×6, 4×1, 5×5, 6×2, 7×1, 8×4, 10, 11, 12
* one_way_doors: `-1` 26, 3, 4, 5
* multi_floor: 3×1, 4×5, 5×7, 6×11, 7×2, 8×4

## 8. Known limitations and issues to be aware of

1. **Independent review is a separate QA stage.** 18 tasks (one per cell) are
   flagged in `review_queue.jsonl`, and every record carries `review_required`
   and `reviewer_notes`. Gate 4 verifies measurable properties only; whether a
   plan is comfortable to read, and whether any residual ambiguity survives, are
   human judgements handled by the protocol in `docs/VALIDATION.md` §7. Review
   and adversarial-evaluation outcomes are recorded by that stage, not by the
   automated validation report.
2. **Answer imbalance.** `blocked_door` is 25 `Yes` / 5 `No`, `one_way_doors` is
   26 × `-1`, and `critical_door` count mode is 21 × `0`. This means accuracy on
   those cells can be dominated by one class; report per-class breakdowns and be
   careful not to claim "reasoning" from a constant-answer baseline.
3. **Uniform cost model.** Every door and staircase costs 1; there is no
   distance, capacity or time model.
4. **Rectangular rooms only.** Layouts come from a BSP grid partition: no
   L-shaped rooms, corridors or non-grid geometry.
5. **Rendering is bitmap-font based** (`ImageFont.load_default`). Labels are
   measured and fitted, but they will look plain and small at the current
   26 px/cell scale.
6. **Exits are never on the top wall** of a floor (the floor title occupies that
   margin), so exit positions are biased to left/right/bottom.
7. **Difficulty is not yet calibrated against a model.** Levels differ in rooms,
   branching, blocked doors, one-way doors and floors, and the observed means do
   increase monotonically — but whether model accuracy falls monotonically is
   your measurement, not ours.
8. **Whole-plan rotation is disabled** (knob exists, set to 0): it rotated
   labels and floor titles, costing legibility without adding reasoning
   difficulty.
9. **Multi-floor is fixed structured**: exit always on floor 0, start always on
   the top floor, at most two staircases per floor pair.

## 9. How to start evaluation

1. Read `tasks/pilot/validation_report.json`; confirm `counts.valid == 180` and
   every gate has `failed == 0`.
2. Run `python -m factory.dataset --verify --out tasks/pilot` before scoring
   anything; it must print `"ok": true`.
3. Freeze the dataset (hash `tasks/pilot/tasks.jsonl`, see `manifest.json`) before
   the first model call, and reference that hash in the report.
4. Use identical prompts across models. Send the image and `question` only — do
   not include `spec`, `query`, `answer`, `validation` or the scene JSON.
5. Parse with `answer_type`: integer extraction for `int`, case-insensitive
   token match for `Yes`/`No`, exact door id for label answers. Count parse
   failures separately from wrong answers.
6. Report exact-match accuracy per task type and per difficulty, with Wilson 95%
   intervals; a per-class breakdown is essential given §8.2.
7. Do a second full run and report agreement between runs.
8. Inspect at least 50 failures and build an error taxonomy (legend misread,
   arrow direction, floor pairing, counting off-by-one, blocked-door
   counterfactual, unreachable sentinel, parse error, …).

## 10. Division of labour

| M1 (done) | M2 (yours) |
| --- | --- |
| Generate visual tasks and questions | Select multimodal models |
| Compute ground truth with two solvers | Design evaluation prompts |
| Prove solver agreement | Build the answer parser |
| Validate ambiguity and readability | Implement scoring and CIs |
| Build the pilot dataset | Run pilot and final evaluations |
| Tune difficulty on pilot seeds | Analyse performance, error taxonomy |

Please keep the shared task record schema unchanged; additive fields are listed
in §5 so you know which keys are safe to ignore.

## 11. Suggested handover message

> I've completed the ML task-generation and ground-truth subsystem. The handover
> includes the scene specification and graph representation, all six task
> generators, question templates, two independent solvers, solver-agreement and
> ambiguity validation, configurable difficulty, and a reproducible 180-task
> pilot dataset with validation reports and documentation.
>
> Start by running `python -m factory.dataset --verify --out tasks/pilot` and
> reading `validation_report.json` before any model calls. Ground-truth
> conventions, known limitations and the answer distribution are in
> `docs/HANDOVER_M1_TO_M2.md`. Keep the shared schema unchanged unless we agree
> on a modification.
