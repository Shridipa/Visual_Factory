# Task catalog

Six reasoning types, three difficulty levels, ten valid tasks per cell in the
pilot dataset. Question wording varies (two templates per type), but the answer
convention is fixed per type and recorded in each task as `answer_semantics`.

Common inputs for every task: the rendered floor plan (rooms labelled with
letters, doors `D#`, exits `E#`, staircases `S#`, legend) and the natural-language
question. Common conventions: passing a door is one transition, a staircase is
one transition, blocked doors are impassable, arrows show the only allowed
direction.

---

## T1 — Shortest route to the exit (`shortest_route`)

* **Reasoning tested**: graph shortest path in an unweighted, undirected plan.
* **Query**: `start_room`, `exit_label`.
* **Answer**: `int` — minimum number of doors passed, including the exit door;
  `-1` if no route exists. (Pilot: routes were 2–8; no `-1` occurs because the
  generator requires a reachable exit.)
* **Ground truth**: BFS distance from start to the exit's virtual node.
* **Difficulty**: d1 6 rooms with a spanning tree only; d2 9 rooms with 2
  redundant doors; d3 13 rooms with 4 redundant doors, so several routes of
  similar length compete and the model must count rather than pick a direction.
* **Edge cases**: two distinct shortest routes must still give one number;
  blocked doors on the path must be routed around; the exit door itself counts.

## T2 — Blocked-door impact (`blocked_door`)

* **Reasoning tested**: counterfactual reachability — remove one edge, compare.
* **Query**: `start_room`, `exit_label`, `door_id`.
* **Answer**: `str` — `"Yes"` if the exit is still reachable after that door is
  closed, `"No"` if it is not.
* **Ground truth**: reachability before and after deleting the edge.
* **Difficulty**: overrides give every level at least 2 redundant doors, so both
  outcomes exist in every cell; d2/d3 add pre-blocked doors that already force a
  detour, which makes "is this door the last link?" harder.
* **Edge cases**: a redundant door closure (`Yes`), a severing closure (`No`),
  doors already blocked elsewhere in the plan (never chosen as the subject).
* **Pilot distribution**: 25 `Yes`, 5 `No` — imbalanced, see limitations.

## T3 — Critical door identification (`critical_door`)

* **Reasoning tested**: articulation/bridge reasoning over a plan rather than a
  single path.
* **Query**: `start_room`, `exit_label`, `mode`.
* **Answer**:
  * `mode="count"` → `int`, the number of interior doors whose single closure
    disconnects the start from the exit (may be 0);
  * `mode="label"` → `str`, the door label, only when exactly one such door
    exists.
* **Ground truth**: for each open interior door, remove it and test
  connectivity; label mode is rejected unless exactly one answer exists.
* **Difficulty**: extra doors increase from 2 to 5, so most d2/d3 layouts are
  redundant and the answer is often 0; d1 has a chain neighbourhood where a
  unique critical door is easier to see.
* **Edge cases**: zero critical doors (a valid, non-degenerate answer), several
  critical doors (count mode keeps the task well defined), exit room hanging off
  a single door (rejected when the answer would be trivial).
* **Pilot distribution**: 21 tasks answered `0`, 4 answered `2`, and 5 label
  answers (`D5`×3, `D7`, `D9`).

## T4 — Reachable rooms within N (`reachable_rooms`)

* **Reasoning tested**: bounded exploration and counting, not single-path
  search; requires treating the budget as inclusive and excluding the start.
* **Query**: `start_room`, `max_transitions` (N ∈ 1..6 in practice).
* **Answer**: `int` — rooms whose shortest door-distance is `1..N`, **excluding**
  the starting room. The convention is stated in every question.
* **Ground truth**: BFS with a cutoff; count rooms, not exits.
* **Difficulty**: N is chosen so the count is strictly between 1 and all rooms;
  larger layouts make distractor rooms (close by coordinates, far by doors)
  matter more.
* **Edge cases**: N=0 gives 0; rooms reachable by several routes are counted
  once; rooms behind blocked doors are excluded.
* **Pilot distribution**: answers span 1–12 (1×5, 2×3, 3×6, 4×1, 5×5, 6×2, 7×1,
  8×4, 10, 11, 12).

## T5 — One-way doors (`one_way_doors`)

* **Reasoning tested**: directional reasoning — an arrow changes reachability
  and route length, and requires reading the legend.
* **Query**: `start_room`, `exit_label`.
* **Answer**: `int` — minimum doors respecting arrows, `-1` if impossible.
* **Ground truth**: BFS over the directed graph.
* **Difficulty**: at least one door on the discovered route is reversed so the
  arrow genuinely changes the answer (verified against the undirected distance);
  d2 adds 1 decoy one-way door and d3 adds 2, including doors not on the route.
* **Edge cases**: an arrow that makes the exit unreachable (`-1`), a one-way door
  that forces a longer detour, arrows pointing away from the start room.
* **Pilot distribution**: 26 tasks answered `-1`, four answered 3–5. Unreachable
  is over-represented — see limitations.

## T6 — Multi-floor evacuation (`multi_floor`)

* **Reasoning tested**: cross-floor integration; the model must pair the same
  staircase on two floors and must not assume that rooms stacked vertically are
  connected.
* **Query**: `start_room`, `exit_label`.
* **Answer**: `int` — minimum connections, where each door and each staircase
  counts once.
* **Ground truth**: BFS over the floor-aware graph; staircases are ordinary
  edges between rooms on adjacent floors.
* **Difficulty**: d1 two floors × 5 rooms with one staircase; d2 two floors × 6
  rooms with 1–2 staircases and one blocked door; d3 three floors with 1–2
  staircases per floor pair plus a one-way door.
* **Edge cases**: a staircase on a different branch than the shortest door-only
  path, a blocked staircase forcing the alternative, identical coordinates on
  different floors (never a connection).
* **Pilot distribution**: answers 3–8 (3×1, 4×5, 5×7, 6×11, 7×2, 8×4).

---

## Answer types and scoring

| task type | `answer_type` | parsing notes for M2 |
| --- | --- | --- |
| shortest_route | `int` | plain integer; `-1` sentinel documented |
| blocked_door | `str` | exactly `Yes` / `No` |
| critical_door (count) | `int` | 0 is a valid answer |
| critical_door (label) | `str` | door id such as `D5` as printed in the image |
| reachable_rooms | `int` | convention excludes the start room |
| one_way_doors | `int` | `-1` sentinel documented in the question |
| multi_floor | `int` | staircases count as one connection |

## What the six types deliberately do *not* share

* T1/T2/T4 are non-directional by configuration, so a wrong answer there cannot
  be blamed on arrows.
* T3 is the only type whose answer can be a door identity.
* T4 is the only type with a counting answer.
* T5 is the only single-floor type where direction changes reachability.
* T6 is the only type where the answer depends on floor pairing.
