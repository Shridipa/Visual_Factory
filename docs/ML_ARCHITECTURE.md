# ML architecture

## 1. Pipeline

```
seed + (task type, difficulty, config)
        │
        ▼
BaseGenerator ──► SceneSpec ──┬──► render.py ──► PNG ──► SHA-256
   (retry loop)              ├──► templates.py ──► question
                             └──► solvers.py + solvers_alt.py ──► answers
                                        │
                                        ▼
                              validate_ml.py (gates 1–5)
                                        │
                                        ▼
                             dataset.py ──► tasks.jsonl + images/
```

Every artefact in a task record is a pure function of
`(task_type, difficulty, seed, config, versions)`. Nothing consults the rendered
image, a model output, or global random state.

## 2. Scene representation (`factory/spec.py`)

Pydantic v2 models, all frozen and `extra="forbid"`:

| model | contents |
| --- | --- |
| `FloorPlan` | `index`, `label`, `grid_width`, `grid_height` |
| `Room` | `id`, `label` (letters, ≤4 chars), `floor`, `x0,y0,x1,y1` in grid cells |
| `Door` | `id`, `floor`, `kind` (`internal` / `exit` / `stair`), `a_room`, `b_room`, `exit_label`, `state` (`open`/`blocked`), `direction` (`both`/`a_to_b`/`b_to_a`), `anchor`, `b_anchor` |
| `Distractor` | `id`, `label`, `room_id`, `anchor`, `label_rotation` |
| `SceneSpec` | scene id, task type, seed, difficulty, floors, rooms, doors, entry room, distractors, knobs, notes |

`scene_problems()` enforces the contract that keeps image and graph consistent:

* unique room ids **and unique room labels** (a duplicated letter would make a
  question ambiguous);
* rooms inside their grid and mutually non-overlapping per floor;
* floors indexed contiguously from 0;
* every interior door sits on the wall its two rooms actually share, and every
  exit sits on an outer wall of its room;
* no door connects a room to itself, no two doors share a grid cell;
* staircases connect rooms on adjacent floors only, and both anchors lie inside
  their rooms — different floors are **never** connected by coordinate
  coincidence;
* at least one exit, at most two, with unique `E#` labels.

`query_problems()` ties the task query to the scene: start room must exist and
match `entry_room`, exit label must exist, a hypothetical closure must target an
existing *open interior* door, and the T4 budget may not exceed the room count.

## 3. Graph construction

For solving, rooms are nodes and doors are edges (see `factory/solvers.py`):

* each exit label becomes one virtual node `EXIT::E#`; the exit door is a single
  edge from its room to that node, so "number of doors passed" is exactly the
  path length;
* `state == "blocked"` contributes no edge;
* `direction == "both"` adds both arcs, `a_to_b` / `b_to_a` adds one;
* a staircase is one edge between its two rooms; it costs one transition like
  any door.

The generators use a *separate* construction-time BFS (`factory/generators/base.py`)
only to shape a puzzle (e.g. reject a scene whose exit is unreachable). That
oracle never publishes an answer.

## 4. Layout and door placement (`factory/layout.py`)

Rooms come from a randomised binary space partition of the floor grid, so they
tile the floor, never overlap, and adjacency is derived from real shared walls.
Doors are then placed on free cells of those walls, guaranteeing "drawn door ⇒
valid connection".

Connectivity per floor is a random spanning tree plus `extra_doors` redundant
doors, which gives controllable branching and therefore critical doors. Exits are
placed on left, right or bottom outer walls — the top wall is excluded because
the renderer writes the floor title in that margin.

## 5. Generation flow (`factory/generators/`)

`BaseGenerator.generate()` seeds a private `random.Random` per attempt:

```
seed * 1_000_003 + attempt * 104_729 + sum(map(ord, task_type))
```

and retries up to `max_attempts` (40) until the task-specific contract holds.
Discarded attempts are collected in `attempt_failures` and published in
`candidate_rejections.jsonl`, so a "perfect" dataset still shows which
candidate scenes were rejected and why.

Shared construction steps: `_build_rooms` → `_add_base_doors` → `_add_exit` →
`_add_stairs` (multi-floor) → `_block_doors` → `_randomize_one_way` →
`_add_distractors` → `_make_spec`.

Each subclass then picks the entry room, its query, and rejects scenes that make
the reasoning trivial (route shorter than 2, no informative T4 budget, no
staircase on the shortest multi-floor route, …).

## 6. Rendered image (`factory/render.py`)

A deterministic Pillow drawing at `CELL = 26` px per grid cell:

* rooms as outlined rectangles with large letter labels centred by measured font
  metrics;
* doors as white gaps in the wall with two jamb stubs; exits as a thick green
  bar with an `E#` label outside the wall; blocked doors as a red X; one-way
  doors as a blue arrow pointing in the permitted direction;
* staircases as a small stepped box labelled `S#`, the same id on both floors,
  which replaces connector lines and is explained in the legend;
* labelled non-traversable objects (plant, box, …) drawn as outlined dots;
* a legend that lists exactly the symbols the scene uses, plus the convention
  "a door and a staircase each count as one connection".

`check_label_fit()` measures every room label, object and staircase footprint in
*room-local* pixels and fails if any of them overlaps another or crosses a room
boundary. PNG bytes are encoded with `optimize=False` and no metadata, so the
hash is stable.

## 7. Question generation (`factory/templates.py`)

Two wording templates per task type (and per T3 mode), chosen by the generation
RNG. Fields are filled with image-visible names only: `Room A`, `Exit E1`,
`Door D3`, `Floor 2`, `N`. Each task type declares `REQUIRED_CONCEPTS` — the
convention phrase the question must contain ("minimum", "excluding the room the
person starts in", "arrow", …) — and gate 4 re-checks it on the rendered text.

`expected_semantics()` writes the scoring convention into every record so M2
does not have to re-derive it from prose.

## 8. Validation (`factory/validate_ml.py`)

| gate | checks |
| --- | --- |
| 1 schema & contract | scene problems, query problems, query parses, question non-empty |
| 2 solver agreement | primary value == alternative value **and** same type |
| 3 task quality | no answer leakage, answer in range, referents visible in the question, declared answer type matches |
| 4 unambiguity & readability | convention stated, labels legible (measured), legend covers every symbol used, unique T3 label answer |
| 5 integrity | image hash present and well formed, versions recorded, knobs recorded |

Gate 4 enforces only machine-checkable properties. Properties that require human
judgement (is the plan *comfortable* to read?) are surfaced via
`review_required` / `reviewer_notes` and collected in `review_queue.jsonl` for the
independent review stage described in `docs/VALIDATION.md`; they are not reported
as automated passes. Aggregate gate coverage and measured evidence are also in
`docs/VALIDATION.md`.

## 9. Difficulty (`factory/difficulty.py`, `configs/difficulty.json`)

Three levels, plus per-task overrides so that each task type isolates one skill
(T1/T2/T4 contain no one-way doors; direction is T5's subject).

| knob | d1 | d2 | d3 |
| --- | --- | --- | --- |
| grid | 24×18 | 30×22 | 36×26 |
| rooms | 6 | 9 | 13 |
| extra (redundant) doors | 0 | 2 | 4 |
| blocked doors | 0 | 1 | 2 |
| one-way doors | 0 | 1 | 2 |
| distractors | 1 | 3 | 5 |
| label rotation probability | 0.0 | 0.25 | 0.5 |
| contrast | 1.0 | 0.95 | 0.9 |

Observed on the pilot dataset (mean per task):

| level | rooms | doors | blocked | floors |
| --- | --- | --- | --- | --- |
| d1 | 6.67 | 7.33 | 0.0 | 1.17 |
| d2 | 9.50 | 11.83 | 0.83 | 1.17 |
| d3 | 13.33 | 18.33 | 1.50 | 1.33 |

The floor averages exceed 1 because the multi-floor cells are counted in every
level. Whole-plan rotation is supported (`rotation` knob) but set to 0 at all
levels: rotating the plan also rotated room labels and floor titles, which cost
legibility without adding reasoning difficulty.

## 10. Determinism

* No global random state: each attempt owns a `random.Random`.
* `canonical_json` (sorted keys, compact separators) for spec hashing.
* Images saved without metadata.
* `check_determinism()` regenerates a record from its recorded seed and compares
  spec, question, image hash, and both solver answers. The dataset run samples
  one task per task type; all 6 passed.

## 11. Extension points

* New task type: add a `Query` model in `spec.py`, a generator subclass, a
  template block, a `solve()` branch in both solvers, and a knob override.
* New domain symbol: add it to `Door`/`Distractor`, to the renderer, and to
  `required_legend_keys()` — gate 4 then enforces legend coverage automatically.
* New difficulty knob: add it to `DEFAULT_DIFFICULTY` **and**
  `configs/difficulty.json`; a test asserts the two stay identical.
