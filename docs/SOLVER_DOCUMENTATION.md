# Solver documentation

Two independent solvers compute the ground truth. Both read only the
`SceneSpec` — never the rendered PNG, never a model output.

## Shared contract

* Nodes are rooms; each emergency exit is one extra virtual node
  (`EXIT::E#`), reached through a single edge from the room that contains it, so
  a path length equals "doors passed".
* `state == "blocked"` doors contribute no edge.
* `direction == "both"` contributes both arcs; `a_to_b` / `b_to_a` contributes one.
* A staircase is one edge; it never costs more than a door.
* Unreachable ⇒ `-1` (routes) or `0` (T4 counts).

## Primary solver — `factory/solvers.py` (NetworkX)

| operation | implementation |
| --- | --- |
| graph | `nx.DiGraph` with room and exit nodes |
| shortest route | `nx.shortest_path_length`, `NetworkXNoPath` → `-1` |
| T4 reachable rooms | `nx.single_source_shortest_path_length(..., cutoff=N)`, counting room nodes only |
| T2 blocked-door | compare `shortest_path_length` before/after adding the door to the blocked set |
| T3 critical doors | `nx.bridges` on the undirected connectivity graph, then confirm the removed bridge separates start from exit; doors represented by parallel edges are skipped (`len(ids) != 1`) |

## Alternative solver — `factory/solvers_alt.py` (no graph library)

* Explicit `dict[str, list[str]]` adjacency lists, `collections.deque` queue.
* Hand-written level-order BFS producing a distance table; the exit distance is
  `min(distance[room] + 1)` over rooms that carry the exit.
* T2/T3 computed by **brute force**: every candidate door is added to a
  "blocked" set and connectivity is recomputed from scratch.
* T4 counts entries with `1 <= distance <= N` from the same BFS table.

The file imports nothing from `factory.solvers` and shares no traversal code —
agreement is therefore evidence, not a tautology. Shared *inputs* are the
specification models, which is the point: two implementations of the same
documented contract.

## Algorithmic differences that make agreement meaningful

| aspect | primary | alternative |
| --- | --- | --- |
| data structure | `networkx.DiGraph` | plain dicts + deque |
| shortest path | library shortest-path routine | hand-written BFS levels |
| exit modelling | virtual exit node | "rooms holding the exit" + 1 |
| T3 method | bridge detection + confirmation | remove every door and re-run BFS |
| T3 parallel doors | explicit skip via edge→door map | emerges naturally (other path survives) |
| failure mode | library exception handling | explicit `-1` sentinel |

## Correctness assumptions

1. A door is passable only when `state == "open"`.
2. `direction == "both"` means fully bidirectional; the renderer draws an arrow
   only for non-`both` doors, so an arrow always implies a restriction.
3. Staircases join rooms on adjacent floors and cost exactly one transition.
4. Distractors are not traversable and never become graph nodes.
5. The exit is reachable at distance `d(room) + 1` from the start, i.e. the exit
   door itself counts as a transition. Every question states this convention
   ("a door and a staircase each count as one connection").
6. T4 excludes the starting room; the convention is spelled out in the question.

## Known limitations

* Uniform cost only: door and staircase traversal both cost 1. There is no
  metric distance, capacity or time model.
* The solvers assume a well-formed spec; `scene_problems()` is the gate that
  makes queries meaningful, and gate 1 runs before gate 2.
* T3 bridge detection assumes the interior-door subgraph has at most one door per
  room pair; two parallel doors are treated correctly (skipped) but do not
  appear in generated scenes anyway (the BSP places one door per wall cell).
* Both solvers are deterministic and side-effect free; they allocate a graph per
  call, which is fine at pilot scale (180 tasks regenerate in seconds).

## Agreement results

* Pilot dataset: **180 / 180** tasks agree (`gates.2 = 180 passed / 180 tested`).
* Development gate sweep (18 cells × 6 seeds, re-run after the final renderer and
  difficulty changes): **108 / 108** tasks passed every gate.
* Disagreement handling is implemented in `factory/dataset.py`: a disagreeing
  task fails gate 2, is written to `rejections.jsonl` with both answers and its
  spec, and is excluded from `tasks.jsonl`. No task was forced through.
* `python -m factory.dataset --verify --out tasks/pilot` re-solves every record
  from its stored spec and reports any disagreement or answer mismatch. Latest
  run: 180 verified, 0 problems.

## Reproducing the checks

```bash
python -m pytest -q tests/test_solvers.py tests/test_solver_agreement.py
python -m factory.dataset --verify --out tasks/pilot
```
