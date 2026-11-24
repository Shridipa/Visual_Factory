"""Alternative ground-truth solver, written independently of the primary one.

Differences from :mod:`factory.solvers` (deliberate, so that agreement is
evidence rather than tautology):

* no third-party graph library -- plain ``dict`` adjacency lists and
  ``collections.deque`` queues;
* critical doors are found by brute force: every candidate door is removed and
  the connectivity is recomputed, instead of bridge detection;
* distances are produced by a hand-written level-order BFS that records the
  door used, rather than by a shortest-path routine.

Both solvers read the same scene specification (the shared *contract*, not a
shared implementation).
"""

from __future__ import annotations

from collections import deque
from typing import Any

from .spec import SceneSpec, parse_query


class SolverError(ValueError):
    """The scene/query combination has no well-defined answer."""


def _adjacency(
    spec: SceneSpec, extra_blocked: frozenset[str] = frozenset()
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Directed neighbour lists plus ``exit label -> rooms with that exit``."""

    neighbours: dict[str, list[str]] = {room.id: [] for room in spec.rooms}
    exits: dict[str, list[str]] = {}
    for door in spec.doors:
        if door.state == "blocked" or door.id in extra_blocked:
            continue
        if door.kind == "exit":
            exits.setdefault(door.exit_label or "", []).append(door.a_room)
            continue
        assert door.b_room is not None
        if door.direction in ("both", "a_to_b"):
            neighbours[door.a_room].append(door.b_room)
        if door.direction in ("both", "b_to_a"):
            neighbours[door.b_room].append(door.a_room)
    return neighbours, exits


def _levels(neighbours: dict[str, list[str]], start: str) -> dict[str, int]:
    """Breadth-first distance table (``{room: transitions}``)."""

    if start not in neighbours:
        return {}
    distances = {start: 0}
    frontier: deque[str] = deque([start])
    while frontier:
        node = frontier.popleft()
        for neighbour in neighbours[node]:
            if neighbour not in distances:
                distances[neighbour] = distances[node] + 1
                frontier.append(neighbour)
    return distances


def doors_to_exit(
    spec: SceneSpec,
    start: str,
    exit_label: str,
    extra_blocked: frozenset[str] = frozenset(),
) -> int:
    """Fewest doors from ``start`` to the exit, counting the exit door itself."""

    neighbours, exits = _adjacency(spec, extra_blocked)
    distances = _levels(neighbours, start)
    best: int | None = None
    for room_id in exits.get(exit_label, []):
        if room_id in distances:
            candidate = distances[room_id] + 1
            best = candidate if best is None else min(best, candidate)
    return -1 if best is None else best


def rooms_within(
    spec: SceneSpec,
    start: str,
    limit: int,
    extra_blocked: frozenset[str] = frozenset(),
) -> int:
    neighbours, _exits = _adjacency(spec, extra_blocked)
    distances = _levels(neighbours, start)
    return sum(1 for room_id, distance in distances.items() if 1 <= distance <= limit)


def critical_doors(
    spec: SceneSpec,
    start: str,
    exit_label: str,
    extra_blocked: frozenset[str] = frozenset(),
) -> list[str]:
    """Every interior door whose removal disconnects the start from the exit."""

    candidates = [
        door.id
        for door in spec.doors
        if door.kind == "internal" and door.state == "open" and door.id not in extra_blocked
    ]
    found: list[str] = []
    for door_id in candidates:
        if doors_to_exit(spec, start, exit_label, extra_blocked | {door_id}) < 0:
            found.append(door_id)
    return sorted(found)


def blocked_door_answer(
    spec: SceneSpec, start: str, exit_label: str, door_id: str
) -> str:
    if doors_to_exit(spec, start, exit_label) < 0:
        raise SolverError("exit is unreachable before the hypothetical closure")
    return "No" if doors_to_exit(spec, start, exit_label, frozenset({door_id})) < 0 else "Yes"


def solve(spec: SceneSpec, task_type: str | None = None, query: dict[str, Any] | None = None) -> Any:
    task_type = task_type or spec.task_type
    query = query or {}
    parsed = parse_query(task_type, query)

    if task_type == "blocked_door":
        assert hasattr(parsed, "exit_label") and hasattr(parsed, "door_id")
        return blocked_door_answer(spec, parsed.start_room, parsed.exit_label, parsed.door_id)
    if task_type == "critical_door":
        assert hasattr(parsed, "exit_label")
        return critical_doors(spec, parsed.start_room, parsed.exit_label)
    if task_type == "reachable_rooms":
        assert hasattr(parsed, "max_transitions")
        return rooms_within(spec, parsed.start_room, parsed.max_transitions)
    if task_type in {"shortest_route", "one_way_doors", "multi_floor"}:
        assert hasattr(parsed, "exit_label")
        return doors_to_exit(spec, parsed.start_room, parsed.exit_label)
    raise SolverError(f"unknown task type {task_type}")
