# Validation and quality assurance

This document describes how the Visual Task Factory task-generation subsystem is
validated, which properties the automated gates actually establish, what evidence
the pilot build provides, and how human review and adversarial evaluation fit into
the wider benchmark quality-assurance process.

Two evidence categories are kept strictly separate throughout this document and
in the dataset:

| category | what it establishes | status in this deliverable |
| --- | --- | --- |
| **A. Automated validation** | The scene specification, question and answer are internally consistent; two independent solvers agree; labels are measurable and legible; legend coverage is complete; artefacts are hash-stable and reproducible. | Implemented, executed on the pilot build, reproducible from the commands in §9. |
| **B. Human review and adversarial evaluation** | Whether the plans are comfortable to read, whether any residual ambiguity survives, whether the intended reasoning is required, and how the benchmark behaves under deliberate attacks and constant-answer baselines. | Instruments and protocols are part of this deliverable (§8). Execution results belong to the benchmark evaluation and QA phase and are **not** claimed here. |

Category A is reported with measured counts. Category B is described as process,
not as completed work. No document in this repository reports a human review or
adversarial-evaluation outcome that has not been produced.

---

## 1. Validation architecture

Validation is layered so that a defect is caught at the cheapest layer that can
detect it.

| layer | mechanism | location |
| --- | --- | --- |
| L0 — construction invariants | Rooms tile the floor, doors sit on genuinely shared walls, exits sit on outer walls, staircases join adjacent floors. Enforced while the scene is built, before anything is rendered. | `factory/layout.py`, `factory/generators/` |
| L1 — schema contracts | Pydantic v2 models plus `scene_problems()` / `query_problems()` reject malformed or contradictory scenes and queries. | `factory/spec.py` |
| L2 — generator contracts | Task-specific predicates reject trivial or ill-posed candidates (route too short, no informative budget, no staircase on the shortest cross-floor route, non-unique T3 label answer). Rejected candidates are logged. | `factory/generators/*.py`, `candidate_rejections.jsonl` |
| L3 — dual-solver ground truth | Primary solver (NetworkX) and alternative solver (plain dicts + deque BFS) compute the answer independently from the same specification. Disagreement is a hard failure. | `factory/solvers.py`, `factory/solvers_alt.py` |
| L4 — validation gates 1–5 | Per-task machine-readable gate report embedded in every record and aggregated in `validation_report.json`. | `factory/validate_ml.py` |
| L5 — dataset verification | `--verify` re-reads the built dataset and independently re-checks schema, geometry, both solvers, answer formatting, and every image hash. | `factory/dataset.py` |
| L6 — regression tests | 143 pytest tests over schema, solvers, agreement, generators, determinism, ambiguity and dataset assembly. | `tests/` |

Layer L5 is deliberately independent of the build path: it reads only the
published artefacts (`tasks.jsonl`, `scenes/*.json`, `images/*.png`) and
recomputes everything, so a build-time bookkeeping error cannot mask itself.

---

## 2. Gate catalogue

Every task record carries `validation.checks`, a list of
`{gate, name, passed, detail}` entries, plus `gates_passed`, `gates_failed` and a
final `passed` boolean. A task with any failed check is excluded from
`tasks.jsonl`; it is written to `rejections.jsonl` with its specification and
both solver answers.

### Gate 1 — schema and contract (4 checks per task)

| check | property established |
| --- | --- |
| `scene_spec_valid` | Unique room ids and labels; rooms inside their grid and non-overlapping per floor; contiguous floor indices; every interior door on a shared wall and every exit on an outer wall; no self-loops; no two doors sharing a grid cell; staircases only between adjacent floors with both anchors inside their rooms; 1–2 exits with unique `E#` labels. |
| `query_contract_valid` | Start room exists and matches `entry_room`; the named exit exists; a hypothetical closure targets an existing open interior door; the T4 budget does not exceed the room count. |
| `query_parses` | The query validates against its typed `Query` model. |
| `question_present` | The rendered question is non-empty. |

Gate 1 is what makes the graph and the drawing describe the same building. It
does not judge whether the question is *answerable by a human* — that is gate 4
and, for subjective properties, §8.

### Gate 2 — solver agreement (1 check per task)

`independent_solvers_agree` requires equal values **and** equal types from the two
solvers. The alternative solver imports nothing from the primary solver and
shares no traversal code; it computes T2 and T3 by removing doors and re-running
BFS from scratch, while the primary uses bridge detection and confirmation.
Agreement is therefore evidence about the shared contract, not a tautology.

Gate 2 establishes internal consistency of the ground truth under two independent
implementations. It cannot establish that both implementations interpret the
intended convention the way a human reader would; that is a review question
(§8).

### Gate 3 — task quality (4 checks per task)

| check | property established |
| --- | --- |
| `no_answer_leakage` | The numeric or token answer does not appear in the question text, with explicit whitelists for the transition budget `N`, the starting floor, and the `-1` sentinel. Yes/No questions are exempt from the token rule because both words are answer instructions. |
| `answer_consistent` | The answer type and range are plausible for the task type: route answers ≥ `-1`; reachable-room counts within `0..rooms-1` and plausible for the budget; critical-door counts non-negative; label answers are strings; blocked-door answers are `Yes`/`No`. |
| `referents_visible` | Every entity the question names (`Room X`, `Exit E#`, `Door D#`) appears in the question with its image-visible label. |
| `answer_type_matches` | The declared `answer_type` matches the Python type actually stored. |

### Gate 4 — unambiguity and readability (3 checks per task, plus 1 conditional)

| check | property established |
| --- | --- |
| `convention_stated` | The question contains the convention phrase its task type requires ("minimum", "excluding the room the person starts in", "arrow", …), taken from `REQUIRED_CONCEPTS`. |
| `labels_legible` | `check_label_fit()` measures every room label, distractor label and staircase footprint in room-local pixels and fails on overlap or boundary crossing. This is a measured property, not an eyeball judgement. |
| `legend_sufficient` | Every symbol the scene actually uses (door, blocked door, exit, one-way arrow, staircase, distractor, multi-floor) has a legend entry. Derived from `required_legend_keys(spec)`. |
| `unique_critical_door` (conditional) | In T3 `label` mode, exactly one critical door exists. |

Gate 4 covers machine-checkable unambiguity: a single well-defined answer,
conventions stated in the text, and measurable label/legend adequacy. Subjective
readability (is the plan *comfortable* to read?) is not machine-checkable and is
routed to the review queue rather than asserted as passed.

### Gate 5 — integrity (3 checks per task)

| check | property established |
| --- | --- |
| `image_hash_present` | A well-formed lowercase SHA-256 is recorded for the rendered image. |
| `versions_recorded` | `spec_version` and `generator_version` equal the constants compiled into the code. |
| `knobs_recorded` | Task type and difficulty are recorded in the scene knobs, so a record is self-describing. |

Gate 5 makes the dataset auditable: a record can be traced to the code version and
the exact image bytes it was built from. `--verify` recomputes the image hash from
disk and compares it with the record.

### Aggregate coverage

| gate | checks per task | pilot check evaluations | failures |
| --- | --- | --- | --- |
| 1 schema and contract | 4 | 720 | 0 |
| 2 solver agreement | 1 | 180 | 0 |
| 3 task quality | 4 | 720 | 0 |
| 4 unambiguity and readability | 3 + 1 conditional | 545 | 0 |
| 5 integrity | 3 | 540 | 0 |
| **total** | | **2 705** | **0** |

The gate-4 total exceeds 540 because the conditional T3 label check runs on the
five label-mode tasks in the pilot build (540 + 5 = 545). Counts are taken from
`tasks/pilot/validation_report.json`; they are check evaluations, not task
counts.

---

## 3. Pilot build evidence

Environment: CPython 3.14.5, numpy 2.4.6, networkx 3.6.1, pillow 12.3.0,
pydantic 2.13.4, pytest 9.0.3. Config: `configs/pilot.json`, base seed
`20261124`, `per_cell = 10`, `max_attempts_per_task = 60`.

| metric | value |
| --- | --- |
| target tasks | 180 |
| valid tasks | 180 |
| complete cells (6 types × 3 difficulties) | 18 / 18 |
| tasks per cell | 10 |
| slot-level rejections | 0 |
| candidate scenes discarded during generation | 7 (logged) |
| gate check evaluations | 2 705, 0 failures |
| determinism re-runs (one task per type) | 6 / 6 identical |
| development gate sweep (18 cells × 6 seeds) | 108 / 108 tasks passed all gates |
| independent verification | 180 verified, 0 problems |

`python -m factory.dataset --verify --out tasks/pilot` output on the current
build:

```json
{
  "directory": "tasks\\pilot",
  "tasks": 180,
  "verified": 180,
  "problems": [],
  "ok": true
}
```

Verification re-hashes every PNG, re-validates every stored specification,
re-runs both solvers from the specification, and re-formats every answer. It does
not trust the build-time report.

### Artefact hashes

`manifest.json` records byte sizes and SHA-256 hashes for the four JSONL
artefacts, so a consumer can confirm it is reading the build described here.

| artefact | bytes | SHA-256 |
| --- | --- | --- |
| `tasks.jsonl` | 1 214 396 | `8c75324ba77ac6a9f18bb28ed1c7f87315ea3d635db914d93e895130df07c4b4` |
| `rejections.jsonl` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (empty file) |
| `candidate_rejections.jsonl` | 1 417 | `0c19bfa7be5f2192300e6a14bd9f7fd2ed11afd7384fab188389f978847d86df` |
| `review_queue.jsonl` | 6 130 | `44898af811d2657a4a77a2a5e861ae758798aa840d55178306cf6b05773514e1` |

### Determinism evidence

Generation uses a private `random.Random` per attempt, seeded as
`seed * 1_000_003 + attempt * 104_729 + sum(map(ord, task_type))`. There is no
global random state. Specifications are hashed with canonical JSON (sorted keys,
compact separators); PNGs are encoded without metadata. `check_determinism()`
regenerates a record from its stored seed and compares the specification,
question, image hash and both solver answers. The pilot run sampled one task per
task type and all six matched. A dedicated test module
(`tests/test_determinism.py`, 7 tests) exercises the same property across types.

### Difficulty evidence

Configured knobs and observed means from `validation_report.json`:

| level | rooms | redundant doors | blocked | one-way | floors | observed rooms | observed doors | observed blocked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d1 | 6 | 0 | 0 | 0 | 1 | 6.67 | 7.33 | 0.00 |
| d2 | 9 | 2 | 1 | 1 | 1 | 9.50 | 11.83 | 0.83 |
| d3 | 13 | 4 | 2 | 2 | 1 | 13.33 | 18.33 | 1.50 |

Observed floor means exceed 1 because multi-floor cells are present at every
level (1.17, 1.17, 1.33). These numbers show that structural complexity increases
monotonically; they do not show that model accuracy decreases monotonically. That
is an evaluation measurement (§8).

---

## 4. Automated test coverage

`python -m pytest -q` → **143 passed**.

| module | tests | what is asserted |
| --- | --- | --- |
| `tests/test_spec.py` | 20 | Schema acceptance/rejection, geometry and query contracts, malformed queries reported rather than raised. |
| `tests/test_solvers.py` | 16 | Both solvers on hand-built fixtures: chain, cycle, blocked doors, one-way doors, multi-floor, unreachable sentinels, T3 count/label, T4 cutoffs. |
| `tests/test_solver_agreement.py` | 19 | Cross-solver agreement on fixtures and on a matrix of generated tasks, including type equality. |
| `tests/test_generators.py` | 45 | Every task type generates valid scenes at every difficulty; task-specific predicates; no answer leakage; query/scene consistency; attempt logging. |
| `tests/test_determinism.py` | 7 | Same seed/config reproduces spec, question, answer and image hash; different seeds differ. |
| `tests/test_ambiguity.py` | 32 | Label fit and legend coverage on small and crowded rooms, T3 uniqueness, convention phrases present in every template. |
| `tests/test_dataset.py` | 4 | End-to-end build on a reduced config, artefact set, report shape, and `--verify` on the produced dataset. |

The suite is a regression net over the contracts, not a substitute for review:
it asserts what the code promises, including the promise that machine-checkable
ambiguity is caught.

---

## 5. Rejection and triage records

Nothing is forced through the gates. Two rejection records are produced:

* `rejections.jsonl` — **slot-level** rejections: a task that failed any gate.
  Empty in the pilot build (0 of 180 slots).
* `candidate_rejections.jsonl` — **candidate-level** rejections: scenes the
  generator discarded before validation because they would make the question
  trivial or ill-posed. Seven in the pilot build:
  * 6 × "exit room has a single door, unique answer would be trivial";
  * 1 × "cross-floor route is too short to test floor integration".

Publishing candidate rejections means a dataset with zero slot rejections still
shows what was refused and why, instead of implying that every generated scene
was accepted on the first attempt.

The review queue is a third, separate record described in §8.2. It is not a
rejection list and does not affect `counts.valid`.

---

## 6. What automated validation does and does not establish

| established (category A) | not established by automation |
| --- | --- |
| The specification is well formed and geometrically consistent. | That the rendering is comfortable or unambiguous to a human reader. |
| Two independent implementations of the documented contract agree. | That both implementations match a human's reading of the convention. |
| The question does not leak its answer and names only visible referents. | That the question is phrased naturally or cannot be misread. |
| Labels fit their rooms by measurement; the legend covers every symbol. | That a small rendered glyph is recognisable at a glance, or on a compressed screenshot. |
| Artefacts are hash-stable and reproducible from the recorded seed and version. | That the difficulty ordering matches model performance. |
| The dataset contains no gate-failing task. | That the dataset is free of distribution artefacts (see the answer imbalances in `docs/HANDOVER_M1_TO_M2.md` §7–8). |

These boundaries are the reason human review and adversarial evaluation are
treated as a distinct evidence category rather than folded into the gate counts.

---

## 7. Human review and adversarial evaluation in the QA process

Human review and adversarial evaluation are part of the broader benchmark
evaluation and quality-assurance process that follows task generation. They are
specified here so the handover includes the instrument, the protocol and the
recording format. Their results are reported by that process, not by the
automated validation report.

### 7.1 Prepared instrument: the review queue

Each build writes `review_queue.jsonl` with one sampled task per
(type, difficulty) cell — 18 records in the pilot build. Each record carries the
task id, type, difficulty, question, answer, image path and a reason. Two
mechanisms populate it:

* deterministic sampling, one task per cell, so review coverage is uniform and
  reproducible rather than convenience-driven;
* `review_required` / `reviewer_notes`, set by gate 4 when a measured label is
  tight (`room_label_style(...)[0] <= 10` px), so crowded plans are surfaced
  automatically.

Every task record carries these two fields whether or not it is queued, and
`--verify` preserves them. The queue is therefore a stable work item list for an
independent reviewer, and its contents can be regenerated from the same seed.

### 7.2 Review protocol

The protocol below is the intended procedure for the review stage:

1. The reviewer sees only the image and the question; the stored answer and
   specification stay hidden until a judgement is recorded.
2. The reviewer records, per task: the answer they derive, a readability rating,
   and any ambiguity they noticed (label collision, arrow direction, floor
   pairing, legend gap, wording).
3. Derived answers are compared with the stored ground truth. A mismatch is
   treated as a defect report against the task, not against the reviewer, and is
   triaged as either a rendering/contract bug or a question-wording bug.
4. Disagreements between reviewers are adjudicated and the outcome is recorded
   with the task id, so the dataset can carry a review disposition.
5. Any task that fails review is regenerated or excluded through the same
   rejection path used by the gates; review does not override a gate failure.

The schema anticipates this outcome: `validation.review_required` and
`validation.reviewer_notes` already travel with every task, and additive
disposition fields can be added without breaking consumers (see
`docs/HANDOVER_M1_TO_M2.md` §5).

### 7.3 Adversarial evaluation protocol

Adversarial evaluation asks whether the benchmark measures reasoning rather than
shortcuts. The designed test families are:

| family | probe |
| --- | --- |
| constant-answer baseline | Report majority-class accuracy per cell. `blocked_door` (25 `Yes` / 5 `No`), `one_way_doors` (26 × `-1`) and `critical_door` count mode (21 × `0`) are the cells where this baseline is most informative. |
| answer-format sensitivity | Compare exact match, integer extraction and lenient token matching to separate reasoning errors from parsing errors. |
| symbol confusions | Prompt/model variants that stress `D#` vs `E#`, `S#` pairing across floors, and distractor tags that resemble door ids. |
| arrow reversal | T5 tasks where the arrow is the only thing making the route invalid, and decoy arrows off the shortest path. |
| floor-stacking traps | T6 scenes where identical coordinates on different floors are *not* connected, so a coordinate-only reading fails. |
| unreachable sentinel | Tasks whose correct answer is `-1`, checking that the model does not substitute a plausible route length. |
| duplicate parallel routes | Scenes with two shortest routes of equal length, where counting must beat direction-following. |
| image degradation | Downscaling/compression sweeps to find the legibility threshold of the current bitmap-font renderer. |

Each family is defined over existing task metadata (`task_type`, `answer`,
`answer_type`, `query`, `knobs`), so it can be selected from the frozen dataset
without regenerating scenes. Results from these families are reported by the
evaluation stage alongside per-type and per-difficulty accuracy with confidence
intervals; they are not part of the automated gate report.

### 7.4 Status

* Automated validation (category A): implemented and executed; results in §2–§3.
* Human review (category B): instrumented and queued; results are produced and
  recorded by the review stage described in §7.2. This deliverable does not
  report completed review results.
* Adversarial evaluation (category B): protocol defined in §7.3; results are
  produced by the evaluation stage. This deliverable does not report completed
  adversarial-evaluation results.
* No multimodal model has been evaluated against this dataset in this
  deliverable; model evaluation is the receiving engineer's scope.

---

## 8. Reproducing the evidence

From the repository root:

```bash
python -m pip install -r requirements.txt

# full regression suite (143 tests)
python -m pytest -q

# rebuild the pilot dataset from the recorded seed and config
python -m factory.dataset --config configs/pilot.json --out tasks/pilot

# independent verification of the built artefacts
python -m factory.dataset --verify --out tasks/pilot
```

Expected: `143 passed`, and a verification result with `"tasks": 180,
"verified": 180, "problems": [], "ok": true`. Rebuilding overwrites
`validation_report.json`, `manifest.json` and the JSONL records; the seed,
configuration and version constants are recorded in all of them, so a rebuild is
comparable to the hashes in §3.

---

## 9. Claim-to-evidence map

| claim | evidence |
| --- | --- |
| 180 valid tasks, 18/18 cells complete | `tasks/pilot/manifest.json` → `counts`; `validation_report.json` → `counts` |
| every task passed all five gates | `validation_report.json` → `gates`; per-task `validation.checks` in `tasks.jsonl` |
| two independent solvers agree on every task | gate 2 count 180/180; `tests/test_solver_agreement.py`; `--verify` re-solve |
| no answer leakage, referents visible | gate 3 count 720/720; `tests/test_generators.py` |
| measurable legibility and legend coverage | gate 4 count 545/545; `tests/test_ambiguity.py` |
| artefact integrity and reproducibility | gate 5 count 540/540; `manifest.json` hashes; determinism 6/6; `tests/test_determinism.py` |
| rejected candidates are disclosed | `candidate_rejections.jsonl` (7 records) with reasons |
| review work items exist and are reproducible | `review_queue.jsonl` (18 records); `review_required` / `reviewer_notes` in every record |
| human review and adversarial evaluation are not claimed as complete | §7.4 of this document; no review or evaluation result is stored in the dataset |
