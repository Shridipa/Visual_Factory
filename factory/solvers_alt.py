from __future__ import annotations

from collections import deque
from typing import Any

from .spec import SceneSpec, parse_query


class SolverError(ValueError):
    pass


def _adjacency(spec: SceneSpec, extra_blocked: frozenset[str] = frozenset()) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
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


def doors_to_exit(spec: SceneSpec, start: str, exit_label: str, extra_blocked: frozenset[str] = frozenset()) -> int:
    neighbours, exits = _adjacency(spec, extra_blocked)
    distances = _levels(neighbours, start)
    best = min((distances[r] + 1 for r in exits.get(exit_label, []) if r in distances), default=None)
    return -1 if best is None else best


def rooms_within(spec: SceneSpec, start: str, limit: int, extra_blocked: frozenset[str] = frozenset()) -> int:
    neighbours, _exits = _adjacency(spec, extra_blocked)
    return sum(1 for dist in _levels(neighbours, start).values() if 1 <= dist <= limit)


def critical_doors(spec: SceneSpec, start: str, exit_label: str, extra_blocked: frozenset[str] = frozenset()) -> list[str]:
    candidates = [d.id for d in spec.doors if d.kind == "internal" and d.state == "open" and d.id not in extra_blocked]
    return sorted(did for did in candidates if doors_to_exit(spec, start, exit_label, extra_blocked | {did}) < 0)


def blocked_door_answer(spec: SceneSpec, start: str, exit_label: str, door_id: str) -> str:
    if doors_to_exit(spec, start, exit_label) < 0:
        raise SolverError("exit is unreachable before the hypothetical closure")
    return "No" if doors_to_exit(spec, start, exit_label, frozenset({door_id})) < 0 else "Yes"


def solve(spec: SceneSpec, task_type: str | None = None, query: dict[str, Any] | None = None) -> Any:
    task_type = task_type or spec.task_type
    parsed = parse_query(task_type, query or {})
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
