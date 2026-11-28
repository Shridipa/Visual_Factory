from __future__ import annotations

from typing import Any

import networkx as nx

from .spec import SceneSpec, parse_query

ROOM = "room"
EXIT = "exit"


class SolverError(ValueError):
    pass


def exit_node(exit_label: str) -> str:
    return f"EXIT::{exit_label}"


def build_graph(spec: SceneSpec, extra_blocked: frozenset[str] = frozenset()) -> nx.DiGraph:
    graph = nx.DiGraph()
    for room in spec.rooms:
        graph.add_node(room.id, kind=ROOM, floor=room.floor)
    for door in spec.doors:
        if door.state == "blocked" or door.id in extra_blocked:
            continue
        if door.kind == "exit":
            node = exit_node(door.exit_label or "")
            graph.add_node(node, kind=EXIT, floor=door.floor)
            graph.add_edge(door.a_room, node, door=door.id)
            continue
        assert door.b_room is not None
        if door.direction in ("both", "a_to_b"):
            graph.add_edge(door.a_room, door.b_room, door=door.id)
        if door.direction in ("both", "b_to_a"):
            graph.add_edge(door.b_room, door.a_room, door=door.id)
    return graph


def shortest_transitions(spec: SceneSpec, start: str, exit_label: str, extra_blocked: frozenset[str] = frozenset()) -> int:
    graph = build_graph(spec, extra_blocked)
    target = exit_node(exit_label)
    if start not in graph or target not in graph:
        return -1
    try:
        return int(nx.shortest_path_length(graph, start, target))
    except nx.NetworkXNoPath:
        return -1


def reachable_within(spec: SceneSpec, start: str, limit: int, extra_blocked: frozenset[str] = frozenset()) -> int:
    graph = build_graph(spec, extra_blocked)
    if start not in graph:
        return 0
    lengths = nx.single_source_shortest_path_length(graph, start, cutoff=limit)
    return sum(1 for node, dist in lengths.items() if 1 <= dist <= limit and graph.nodes[node].get("kind") == ROOM)


def exit_reachable(spec: SceneSpec, start: str, exit_label: str, extra_blocked: frozenset[str] = frozenset()) -> bool:
    return shortest_transitions(spec, start, exit_label, extra_blocked) >= 0


def critical_doors(spec: SceneSpec, start: str, exit_label: str, extra_blocked: frozenset[str] = frozenset()) -> list[str]:
    target = exit_node(exit_label)
    graph = nx.Graph()
    graph.add_nodes_from(room.id for room in spec.rooms)
    graph.add_node(target)
    pair_doors: dict[frozenset[str], list[str]] = {}
    for door in spec.doors:
        if door.state == "blocked" or door.id in extra_blocked:
            continue
        if door.kind == "exit":
            graph.add_edge(door.a_room, target)
            continue
        assert door.b_room is not None
        graph.add_edge(door.a_room, door.b_room)
        if door.kind == "internal":
            pair_doors.setdefault(frozenset((door.a_room, door.b_room)), []).append(door.id)
    if start not in graph or target not in graph:
        return []
    found: list[str] = []
    for first, second in nx.bridges(graph):
        if target in (first, second):
            continue
        ids = pair_doors.get(frozenset((first, second)), [])
        if len(ids) != 1:
            continue
        trial = graph.copy()
        trial.remove_edge(first, second)
        if not nx.has_path(trial, start, target):
            found.append(ids[0])
    return sorted(found)


def blocked_door_answer(spec: SceneSpec, start: str, exit_label: str, door_id: str) -> str:
    if shortest_transitions(spec, start, exit_label) < 0:
        raise SolverError("exit is unreachable before the hypothetical closure")
    return "Yes" if shortest_transitions(spec, start, exit_label, frozenset({door_id})) >= 0 else "No"


def solve(spec: SceneSpec, task_type: str | None = None, query: dict[str, Any] | None = None) -> Any:
    task_type = task_type or spec.task_type
    parsed = parse_query(task_type, query or {})
    if task_type in {"shortest_route", "one_way_doors", "multi_floor"}:
        assert hasattr(parsed, "exit_label")
        return shortest_transitions(spec, parsed.start_room, parsed.exit_label)
    if task_type == "blocked_door":
        assert hasattr(parsed, "exit_label") and hasattr(parsed, "door_id")
        return blocked_door_answer(spec, parsed.start_room, parsed.exit_label, parsed.door_id)
    if task_type == "critical_door":
        assert hasattr(parsed, "exit_label")
        return critical_doors(spec, parsed.start_room, parsed.exit_label)
    if task_type == "reachable_rooms":
        assert hasattr(parsed, "max_transitions")
        return reachable_within(spec, parsed.start_room, parsed.max_transitions)
    raise SolverError(f"unknown task type {task_type}")
