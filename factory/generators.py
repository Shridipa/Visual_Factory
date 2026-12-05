from __future__ import annotations

import random
import re
from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

from .difficulty import load_difficulty_config, resolve_knobs
from .layout import (
    Rect,
    all_pairs,
    anchor_on_wall,
    interior_point,
    outer_wall_cells,
    partition_floor,
    points_close,
    shared_walls,
)
from .spec import Distractor, Door, FloorPlan, Room, SceneSpec
from .templates import render_question

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DISTRACTOR_OBJECTS = ("Plant", "Box", "Cabinet", "Chair", "Desk", "Fridge", "Trolley", "Bin", "Shelf")


class RejectTask(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class Built:
    spec: SceneSpec
    query: dict[str, Any]
    question: str


def label_for(index: int) -> str:
    return LETTERS[index] if index < 26 else LETTERS[index // 26 - 1] + LETTERS[index % 26]


def build_adjacency(rooms: list[Room], doors: list[Door], blocked_extra: frozenset[str] = frozenset()) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    adjacency: dict[str, list[str]] = {room.id: [] for room in rooms}
    exits: dict[str, list[str]] = {}
    for door in doors:
        if door.state == "blocked" or door.id in blocked_extra:
            continue
        if door.kind == "exit":
            exits.setdefault(door.exit_label or "", []).append(door.a_room)
            continue
        assert door.b_room is not None
        if door.direction in ("both", "a_to_b"):
            adjacency[door.a_room].append(door.b_room)
        if door.direction in ("both", "b_to_a"):
            adjacency[door.b_room].append(door.a_room)
    return adjacency, exits


def bfs_distances(adjacency: dict[str, list[str]], start: str) -> dict[str, int]:
    distances = {start: 0}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for neighbour in adjacency[node]:
            if neighbour not in distances:
                distances[neighbour] = distances[node] + 1
                queue.append(neighbour)
    return distances


def exit_transitions(rooms: list[Room], doors: list[Door], start: str, exit_label: str, blocked_extra: frozenset[str] = frozenset()) -> int:
    adjacency, exits = build_adjacency(rooms, doors, blocked_extra)
    distances = bfs_distances(adjacency, start)
    best = min((distances[r] + 1 for r in exits.get(exit_label, []) if r in distances), default=None)
    return -1 if best is None else best


def room_distances(rooms: list[Room], doors: list[Door], start: str, blocked_extra: frozenset[str] = frozenset()) -> dict[str, int]:
    adjacency, _exits = build_adjacency(rooms, doors, blocked_extra)
    return bfs_distances(adjacency, start)


def critical_door_ids(rooms: list[Room], doors: list[Door], start: str, exit_label: str) -> list[str]:
    return sorted(
        door.id
        for door in doors
        if door.kind == "internal" and door.state == "open" and exit_transitions(rooms, doors, start, exit_label, frozenset({door.id})) < 0
    )


def undirected_adjacency(rooms: list[Room], doors: list[Door]) -> dict[str, list[str]]:
    adjacency: dict[str, list[str]] = {room.id: [] for room in rooms}
    for door in doors:
        if door.kind == "exit" or door.state == "blocked":
            continue
        assert door.b_room is not None
        adjacency[door.a_room].append(door.b_room)
        adjacency[door.b_room].append(door.a_room)
    return adjacency


def room_path(adjacency: dict[str, list[str]], start: str, target: str) -> list[str]:
    parents: dict[str, str | None] = {start: None}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        if node == target:
            break
        for neighbour in adjacency[node]:
            if neighbour not in parents:
                parents[neighbour] = node
                queue.append(neighbour)
    if target not in parents:
        return []
    path: list[str] = []
    cur: str | None = target
    while cur is not None:
        path.append(cur)
        cur = parents[cur]
    return list(reversed(path))


class BaseGenerator:
    task_type: str = ""
    max_attempts: int = 40

    def __init__(self, difficulty: int, seed: int, config: dict[str, Any] | None = None) -> None:
        if difficulty not in (1, 2, 3):
            raise ValueError(f"difficulty must be 1..3, got {difficulty}")
        self.difficulty = difficulty
        self.seed = seed
        self.config = config or load_difficulty_config()
        self.knobs = resolve_knobs(self.task_type, difficulty, self.config)
        self.rng = random.Random(seed)
        self._scene_id = ""
        self._attempt = 0
        self.attempt_failures: list[str] = []
        self._reset()

    def generate(self, scene_id: str) -> Built:
        self._scene_id = scene_id
        failures: list[str] = []
        self.attempt_failures = []
        for attempt in range(self.max_attempts):
            self._attempt = attempt
            self.rng = random.Random(self.seed * 1_000_003 + attempt * 104_729 + sum(map(ord, self.task_type)))
            self._reset()
            try:
                spec, query = self._build()
                question = render_question(self.task_type, spec, query, self.rng)
                self.attempt_failures = failures
                return Built(spec=spec, query=query, question=question)
            except RejectTask as exc:
                failures.append(f"attempt {attempt + 1}: {exc.reason}")
        raise RejectTask(f"{self.task_type}/d{self.difficulty}: no valid task in {self.max_attempts} attempts; last failures={failures[-3:]}")

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        raise NotImplementedError

    def _reset(self) -> None:
        self._label_index = 0
        self._door_index = 0
        self._floors: list[FloorPlan] = []
        self._rooms: list[Room] = []
        self._doors: list[Door] = []
        self._distractors: list[Distractor] = []
        self._rect_of: dict[str, Rect] = {}
        self._used_cells: dict[int, set[tuple[str, float, int]]] = {}
        self._stair_rooms: set[str] = set()
        self._notes: list[str] = []

    def _scene_index(self) -> int:
        match = re.search(r"\d+$", self._scene_id)
        return int(match.group()) if match else self.seed

    def _next_door_id(self) -> str:
        self._door_index += 1
        return f"D{self._door_index}"

    def _make_floors(self, count: int) -> None:
        if count < 1:
            raise RejectTask("a scene needs at least one floor")
        width, height = int(self.knobs["grid_width"]), int(self.knobs["grid_height"])
        self._floors = [FloorPlan(index=i, label=f"Floor {i}", grid_width=width, grid_height=height) for i in range(count)]

    def _build_rooms(self) -> list[list[Room]]:
        per_floor: list[list[Room]] = []
        wanted = int(self.knobs["rooms"])
        for floor in self._floors:
            rects = partition_floor(self.rng, floor.grid_width, floor.grid_height, wanted)
            if len(rects) < wanted - 1:
                raise RejectTask("floor could not be partitioned into enough rooms")
            floor_rooms: list[Room] = []
            for rect in rects:
                label = label_for(self._label_index)
                self._label_index += 1
                room = Room(id=f"F{floor.index}-{label}", label=label, floor=floor.index, x0=float(rect.x0), y0=float(rect.y0), x1=float(rect.x1), y1=float(rect.y1))
                self._rect_of[room.id] = rect
                floor_rooms.append(room)
            self._rooms.extend(floor_rooms)
            per_floor.append(floor_rooms)
        return per_floor

    def _spanning_tree(self, node_count: int, pairs: list[tuple[int, int, tuple[str, float, int, int]]]) -> list[tuple[int, int]]:
        adjacency: dict[int, list[int]] = {i: [] for i in range(node_count)}
        for i, j, _wall in pairs:
            adjacency[i].append(j)
            adjacency[j].append(i)
        start = self.rng.randrange(node_count)
        visited, frontier, edges = {start}, [start], []
        while frontier:
            node = self.rng.choice(frontier)
            options = [other for other in adjacency[node] if other not in visited]
            if not options:
                frontier.remove(node)
                continue
            chosen = self.rng.choice(options)
            visited.add(chosen)
            frontier.append(chosen)
            edges.append((node, chosen))
        if len(visited) != node_count:
            raise RejectTask("floor layout is not internally connected")
        return edges

    def _add_internal_door(self, a: Room, b: Room) -> Door:
        wall = shared_walls(self._rect_of[a.id], self._rect_of[b.id])
        if wall is None:
            raise RejectTask(f"rooms {a.id} and {b.id} share no wall")
        anchor = anchor_on_wall(self.rng, wall, self._used_cells.setdefault(a.floor, set()))
        if anchor is None:
            raise RejectTask("no free wall cell for an interior door")
        door = Door(id=self._next_door_id(), floor=a.floor, kind="internal", a_room=a.id, b_room=b.id, anchor=anchor)
        self._doors.append(door)
        return door

    def _add_base_doors(self, per_floor: list[list[Room]]) -> None:
        extra = int(self.knobs["extra_doors"])
        for floor_rooms in per_floor:
            pairs = all_pairs([self._rect_of[room.id] for room in floor_rooms])
            tree = self._spanning_tree(len(floor_rooms), pairs)
            used_pairs = {frozenset(pair) for pair in tree}
            for i, j in tree:
                self._add_internal_door(floor_rooms[i], floor_rooms[j])
            spare = [(i, j) for i, j, _w in pairs if frozenset((i, j)) not in used_pairs]
            self.rng.shuffle(spare)
            for i, j in spare[:extra]:
                self._add_internal_door(floor_rooms[i], floor_rooms[j])

    @staticmethod
    def _exit_walls(rect: Rect, floor: FloorPlan) -> list[tuple[str, float, int, int]]:
        return [w for w in outer_wall_cells(rect, floor) if not (w[0] == "h" and abs(w[1]) < 1e-9)]

    def _add_exit(self, room: Room, label: str) -> Door:
        walls = self._exit_walls(self._rect_of[room.id], self._floors[room.floor])
        if not walls:
            raise RejectTask("exit room has no eligible outer wall")
        self.rng.shuffle(walls)
        used = self._used_cells.setdefault(room.floor, set())
        for wall in walls:
            anchor = anchor_on_wall(self.rng, wall, used)
            if anchor is not None:
                door = Door(id=self._next_door_id(), floor=room.floor, kind="exit", a_room=room.id, exit_label=label, anchor=anchor)
                self._doors.append(door)
                return door
        raise RejectTask("no free outer-wall cell for the exit")

    def _add_stairs(self, extra: int = 0) -> None:
        per_pair = 1 + extra
        for lower_index in range(len(self._floors) - 1):
            lower_pool = [r for r in self._rooms if r.floor == lower_index and r.area >= 9 and r.id not in self._stair_rooms]
            upper_pool = [r for r in self._rooms if r.floor == lower_index + 1 and r.area >= 9 and r.id not in self._stair_rooms]
            if not lower_pool or not upper_pool:
                raise RejectTask("no room large enough for a staircase")
            self.rng.shuffle(lower_pool)
            self.rng.shuffle(upper_pool)
            used_upper: set[str] = set()
            placed = 0
            for lower in lower_pool:
                if placed >= per_pair:
                    break
                option = next((r for r in upper_pool if r.id not in used_upper), None)
                if option is None:
                    break
                lr, ur = self._rect_of[lower.id], self._rect_of[option.id]
                self._doors.append(Door(id=self._next_door_id(), floor=lower.floor, kind="stair", a_room=lower.id, b_room=option.id, anchor=(lr.x1 - 0.55, lr.y1 - 0.55), b_anchor=(ur.x1 - 0.55, ur.y1 - 0.55)))
                used_upper.add(option.id)
                self._stair_rooms.update({lower.id, option.id})
                placed += 1
            if placed < per_pair:
                self._notes.append(f"staircases between floors {lower_index}/{lower_index + 1}: {placed} of {per_pair}")

    def _pick_exit_room(self, floor_index: int = 0) -> Room:
        floor = self._floors[floor_index]
        pool = [r for r in self._rooms if r.floor == floor_index and self._exit_walls(self._rect_of[r.id], floor)]
        if not pool:
            raise RejectTask("no room has an eligible outer wall")
        return self.rng.choice(pool)

    def _pick_entry(self, floor_index: int = 0, exclude: frozenset[str] = frozenset()) -> Room:
        pool = [r for r in self._rooms if r.floor == floor_index and r.id not in exclude]
        if not pool:
            raise RejectTask("no candidate start room")
        return self.rng.choice(pool)

    def _setup_single_floor(self) -> tuple[Room, Room]:
        self._make_floors(1)
        self._add_base_doors(self._build_rooms())
        exit_room = self._pick_exit_room()
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        return exit_room, entry

    def _add_distractors(self, count: int, exclude_rooms: frozenset[str] = frozenset()) -> None:
        if count <= 0:
            return
        from .render import check_label_fit

        pool = [r for r in self._rooms if r.area >= 12 and r.id not in exclude_rooms]
        if not pool:
            return
        entry_ref = self._rooms[0].id
        quadrants = (((0.20, 0.34), (0.72, 0.82)), ((0.20, 0.34), (0.18, 0.28)), ((0.66, 0.78), (0.72, 0.82)), ((0.66, 0.78), (0.18, 0.28)))
        for index in range(count):
            obj_tag = f"OBJ-{index + 1:02d}"
            _ = self.rng.choice(DISTRACTOR_OBJECTS)
            for attempt in range(32):
                room = self.rng.choice(pool)
                qx, qy = quadrants[attempt % len(quadrants)]
                anchor = interior_point(self._rect_of[room.id], self.rng.uniform(*qx), self.rng.uniform(*qy))
                if any(points_close(anchor, d.anchor, 1.25) for d in self._doors if d.floor == room.floor):
                    continue
                if any(points_close(anchor, o.anchor, 1.35) for o in self._distractors):
                    continue
                rotation = 90 if self.rng.random() < float(self.knobs["label_noise"]) else 0
                self._distractors.append(Distractor(id=obj_tag, label=obj_tag, room_id=room.id, anchor=anchor, label_rotation=rotation))
                if not check_label_fit(self._make_spec(entry_ref)):
                    break
                self._distractors.pop()
                if rotation != 0:
                    self._distractors.append(Distractor(id=obj_tag, label=obj_tag, room_id=room.id, anchor=anchor, label_rotation=0))
                    if not check_label_fit(self._make_spec(entry_ref)):
                        break
                    self._distractors.pop()

    def _block_doors(self, count: int, entry: str, exit_label: str, protect: frozenset[str] = frozenset()) -> None:
        if count <= 0:
            return
        candidates = [d for d in self._doors if d.kind != "exit" and d.state == "open" and d.id not in protect]
        self.rng.shuffle(candidates)
        blocked = 0
        for door in candidates:
            if blocked >= count:
                break
            trial = [door.model_copy(update={"state": "blocked"}) if other.id == door.id else other for other in self._doors]
            if exit_transitions(self._rooms, trial, entry, exit_label) >= 0:
                self._doors = trial
                blocked += 1
        if blocked < count:
            self._notes.append(f"blocked {blocked} of {count} requested doors")

    def _set_direction(self, door: Door, direction: str) -> Door:
        updated = door.model_copy(update={"direction": direction})
        self._doors = [updated if other.id == door.id else other for other in self._doors]
        return updated

    def _randomize_one_way(self, count: int) -> None:
        if count <= 0:
            return
        candidates = [d for d in self._doors if d.kind == "internal" and d.state == "open" and not d.is_one_way]
        self.rng.shuffle(candidates)
        for door in candidates[:count]:
            self._set_direction(door, self.rng.choice(["a_to_b", "b_to_a"]))

    def _make_spec(self, entry_room: str) -> SceneSpec:
        return SceneSpec(
            scene_id=self._scene_id,
            task_type=cast(Any, self.task_type),
            seed=self.seed,
            difficulty=self.difficulty,
            floors=self._floors,
            rooms=self._rooms,
            doors=self._doors,
            entry_room=entry_room,
            distractors=self._distractors,
            knobs=dict(self.knobs),
            notes=list(self._notes),
        )

    def _finish(self, entry: str) -> SceneSpec:
        self._add_distractors(int(self.knobs["distractors"]), frozenset(self._stair_rooms))
        return self._make_spec(entry)


class ShortestRouteGenerator(BaseGenerator):
    task_type = "shortest_route"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        _exit_room, entry = self._setup_single_floor()
        spec = self._finish(entry.id)
        distance = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")
        if distance < 0:
            raise RejectTask("exit is unreachable")
        if distance < 2:
            raise RejectTask("route is too short to be interesting")
        return spec, {"start_room": entry.id, "exit_label": "E1"}


class BlockedDoorGenerator(BaseGenerator):
    task_type = "blocked_door"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        _exit_room, entry = self._setup_single_floor()
        if exit_transitions(self._rooms, self._doors, entry.id, "E1") < 0:
            raise RejectTask("exit must be reachable before the hypothetical closure")
        severing, redundant = [], []
        for door in self._doors:
            if door.kind == "internal" and door.state == "open":
                target = severing if exit_transitions(self._rooms, self._doors, entry.id, "E1", frozenset({door.id})) < 0 else redundant
                target.append(door.id)
        if not severing and not redundant:
            raise RejectTask("no candidate door for the hypothetical closure")
        target_no = self._scene_index() % 2 == 1
        pool = severing if target_no else redundant
        if not pool:
            raise RejectTask("seeking severing door (No answer)" if target_no else "seeking redundant door (Yes answer)")
        door_id = self.rng.choice(pool)
        spec = self._finish(entry.id)
        self._notes.append("hypothetical closure severs the exit" if door_id in severing else "redundant door closure")
        return spec, {"start_room": entry.id, "exit_label": "E1", "door_id": door_id}


class CriticalDoorGenerator(BaseGenerator):
    task_type = "critical_door"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        exit_room, entry = self._setup_single_floor()
        spec = self._finish(entry.id)
        critical = critical_door_ids(spec.rooms, spec.doors, entry.id, "E1")
        mode = "label" if len(critical) == 1 else "count"
        if mode == "label":
            exit_doors = [d for d in spec.doors if d.kind != "exit" and exit_room.id in (d.a_room, d.b_room)]
            if len(exit_doors) < 2 and self._attempt < self.max_attempts // 2:
                raise RejectTask("exit room has a single door, unique answer would be trivial")
        return spec, {"start_room": entry.id, "exit_label": "E1", "mode": mode}


class ReachableRoomsGenerator(BaseGenerator):
    task_type = "reachable_rooms"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        _exit_room, entry = self._setup_single_floor()
        spec = self._finish(entry.id)
        distances = room_distances(spec.rooms, spec.doors, entry.id)
        if not distances:
            raise RejectTask("start room is isolated")
        candidates = [
            steps
            for steps in range(1, min(max(distances.values()), 6) + 1)
            if 1 <= sum(1 for dist in distances.values() if 1 <= dist <= steps) < len(distances)
        ]
        if not candidates:
            raise RejectTask("no informative transition budget")
        return spec, {"start_room": entry.id, "max_transitions": self.rng.choice(candidates)}


class OneWayDoorsGenerator(BaseGenerator):
    task_type = "one_way_doors"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        exit_room, entry = self._setup_single_floor()
        baseline = self._make_spec(entry.id)
        undirected = exit_transitions(baseline.rooms, baseline.doors, entry.id, "E1")
        if undirected < 2:
            raise RejectTask("route is too short")
        path = room_path(undirected_adjacency(baseline.rooms, baseline.doors), entry.id, exit_room.id)
        if len(path) < 2:
            raise RejectTask("no route to the exit")
        path_doors = [(d, u) for u, v in pairwise(path) for d in baseline.doors if d.kind == "internal" and {d.a_room, d.b_room} == {u, v}]
        if not path_doors:
            raise RejectTask("no door on the discovered route")
        door, from_room = self.rng.choice(path_doors)
        self._set_direction(door, "b_to_a" if door.a_room == from_room else "a_to_b")
        self._randomize_one_way(int(self.knobs["one_way"]))
        spec = self._finish(entry.id)
        directed = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")
        if directed == 0:
            raise RejectTask("degenerate directed route")
        if 0 <= directed < 2:
            raise RejectTask("directed route is too short")
        if directed == undirected and self._attempt < self.max_attempts - 6:
            raise RejectTask("one-way constraint did not change the answer")
        target_finite = self._scene_index() % 10 < 6
        if target_finite and directed < 0:
            raise RejectTask("seeking finite directed route")
        if not target_finite and directed >= 0:
            raise RejectTask("seeking unreachable directed route (-1)")
        if directed != undirected:
            self._notes.append("arrows change the answer (directional dependency)")
        return spec, {"start_room": entry.id, "exit_label": "E1"}


class MultiFloorGenerator(BaseGenerator):
    task_type = "multi_floor"

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:
        floor_count = max(2, int(self.knobs["floors"]))
        self._make_floors(floor_count)
        self._add_base_doors(self._build_rooms())
        self._add_stairs(extra=int(self.knobs["extra_stairs"]))
        exit_room = self._pick_exit_room(0)
        self._add_exit(exit_room, "E1")
        entry = self._pick_entry(floor_index=floor_count - 1, exclude=frozenset({exit_room.id}))
        self._block_doors(int(self.knobs["blocked_doors"]), entry.id, "E1")
        self._randomize_one_way(int(self.knobs["one_way"]))
        spec = self._finish(entry.id)
        distance = exit_transitions(spec.rooms, spec.doors, entry.id, "E1")
        if distance < 0:
            raise RejectTask("exit is unreachable from the upper floor")
        if distance < 3:
            raise RejectTask("cross-floor route is too short to test floor integration")
        if self._stairs_on_shortest_route(spec, entry.id, "E1") < 1:
            raise RejectTask("route does not use a staircase")
        return spec, {"start_room": entry.id, "exit_label": "E1"}

    @staticmethod
    def _stairs_on_shortest_route(spec: SceneSpec, start: str, exit_label: str) -> int:
        exit_rooms = {d.a_room for d in spec.exit_doors if d.exit_label == exit_label}
        adjacency: dict[str, list[tuple[str, bool]]] = {r.id: [] for r in spec.rooms}
        for d in spec.doors:
            if d.state == "blocked" or d.kind == "exit":
                continue
            assert d.b_room is not None
            is_stair = d.kind == "stair"
            if d.direction in ("both", "a_to_b"):
                adjacency[d.a_room].append((d.b_room, is_stair))
            if d.direction in ("both", "b_to_a"):
                adjacency[d.b_room].append((d.a_room, is_stair))
        best, stairs, queue = {start: 0}, {start: 0}, deque([start])
        while queue:
            node = queue.popleft()
            for nb, is_stair in adjacency[node]:
                cand, sc = best[node] + 1, stairs[node] + int(is_stair)
                if nb not in best or cand < best[nb] or (cand == best[nb] and sc > stairs[nb]):
                    best[nb], stairs[nb] = cand, sc
                    queue.append(nb)
        return max((stairs[r] for r in exit_rooms if r in stairs), default=0)


GENERATORS: dict[str, type[BaseGenerator]] = {
    "shortest_route": ShortestRouteGenerator,
    "blocked_door": BlockedDoorGenerator,
    "critical_door": CriticalDoorGenerator,
    "reachable_rooms": ReachableRoomsGenerator,
    "one_way_doors": OneWayDoorsGenerator,
    "multi_floor": MultiFloorGenerator,
}

__all__ = [
    "GENERATORS",
    "BaseGenerator",
    "BlockedDoorGenerator",
    "Built",
    "CriticalDoorGenerator",
    "MultiFloorGenerator",
    "OneWayDoorsGenerator",
    "ReachableRoomsGenerator",
    "RejectTask",
    "ShortestRouteGenerator",
]
