# Visual Task Factory — M1 (task generation & ground truth)

Synthetic visual-reasoning benchmark for floor plans and emergency evacuation,
built for the Innodata AI Hackathon. This repository is the **ML Member 1**
deliverable: scene specification, six task generators, two independent
ground-truth solvers, difficulty engineering, validation gates, and a pilot
dataset that a second engineer (M2) can evaluate multimodal models against.

The scene specification is the single source of truth. The image, the question
and the answer are all derived from it, and the answers are computed from the
specification by two independent algorithms — never from the rendered pixels.

## Quick start

```bash
python -m pip install -r requirements.txt

# run the test suite
python -m pytest -q

# regenerate the pilot dataset (180 tasks, deterministic)
python -m factory.dataset --config configs/pilot.json --out tasks/pilot

# re-verify images, hashes, schema and answers
python -m factory.dataset --verify --out tasks/pilot
```

Python 3.11+ is required (developed and tested on CPython 3.14).
Dependencies are pinned in `requirements.txt`: numpy, networkx, pillow, pydantic,
pytest, pandas.

## What is in the box

```
factory/
  spec.py             scene schema, geometry/query contracts
  layout.py           BSP room partitioning, door anchors
  difficulty.py       3 levels + per-task overrides
  templates.py        question templates, answer formatting/semantics
  generators/         base.py + one module per task type (T1–T6)
  solvers.py          primary solver (NetworkX)
  solvers_alt.py      alternative solver (dict adjacency + deque BFS)
  render.py           deterministic Pillow renderer + readability checks
  validate_ml.py      validation gates 1–5
  dataset.py          dataset build, hashing, CLI, verification
configs/
  difficulty.json     difficulty levels and task overrides
  pilot.json          pilot dataset configuration
tasks/pilot/          generated pilot dataset (180 tasks)
tests/                143 pytest tests
docs/                 architecture, task catalog, solvers, handover
```

## Pilot dataset at a glance

| metric | value |
| --- | --- |
| valid tasks | 180 / 180 target |
| cells (6 types × 3 difficulties) | 18, all with 10 valid tasks |
| rejected slots | 0 |
| discarded candidate scenes | 7 (logged in `candidate_rejections.jsonl`) |
| gate 1 (schema/contract) checks | 720 / 720 passed |
| gate 2 (solver agreement) | 180 / 180 passed |
| gate 3 (task quality) checks | 720 / 720 passed |
| gate 4 (unambiguity/readability) checks | 545 / 545 passed |
| gate 5 (integrity) checks | 540 / 540 passed |
| determinism re-runs | 6 / 6 (one task per type) |
| automated tests | 143 passed |
| tasks queued for independent review | 18 (one per cell, in `review_queue.jsonl`) |

## Documentation

* `docs/ML_ARCHITECTURE.md` — architecture, scene representation, generation flow.
* `docs/TASK_CATALOG.md` — what each of T1–T6 tests, inputs, answers, edge cases.
* `docs/SOLVER_DOCUMENTATION.md` — both solvers, their differences and limitations.
* `docs/VALIDATION.md` — validation architecture, gate coverage, measured evidence,
  and the separate human-review / adversarial-evaluation protocols.
* `docs/HANDOVER_M1_TO_M2.md` — dataset layout, schema, conventions, next steps.

## Validation status

Automated validation is implemented and was run on the pilot build: 2 705 gate
check evaluations with 0 failures, 180/180 solver agreements, 6/6 determinism
re-runs, and 143 passing tests. Independent verification re-hashes every image
and re-solves every task from its stored specification.

Human review and adversarial evaluation are a separate evidence category in the
benchmark QA process. This repository provides the review instruments —
`review_queue.jsonl`, `review_required` / `reviewer_notes` on every record — and
the protocols in `docs/VALIDATION.md`. Their results are produced by the review
and evaluation stages and are not claimed here.

## Scope

This repository stops at dataset generation and validation. Model selection,
prompting, answer parsing, scoring, confidence intervals and failure analysis
belong to M2 and are intentionally not implemented here.
