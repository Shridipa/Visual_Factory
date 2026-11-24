"""Shared scene-construction machinery for the six task generators.

Construction-time oracles (BFS over the rooms being built) are used *only* to
shape a puzzle - for example to check that an exit is reachable before a task
is emitted. They never produce a published answer: ground truth always comes
from the two independent solver modules.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..difficulty import load_difficulty_config, resolve_knobs
from ..layout import (
    Rect,
    all_pairs,
    anchor_on_wall,
    interior_point,
    outer_wall_cells,
    partition_floor,
    points_close,
    shared_walls,
)
from ..spec import Door, Distractor, FloorPlan, Room, SceneSpec
from ..templates import render_question

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DISTRACTOR_OBJECTS = (
    "Plant",
    "Box",
    "Cabinet",
    "Chair",
    "Desk",
    "Fridge",
    "Trolley",
    "Bin",
    "Shelf",
)


class RejectTask(Exception):
    """Raised when a candidate scene cannot satisfy its task contract."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class Built:
    """A generated task before ground truth has been computed."""

    spec: SceneSpec
    query: dict[str, Any]
    question: str


def label_for(index: int) -> str:
    """A, B, ... Z, AA, AB ... (globally unique room labels)."""

    if index < 26:
        return LETTERS[index]
    return LETTERS[index // 26 - 1] + LETTERS[index % 26]


# --------------------------------------------------------------------------
# Construction-time graph helpers (never used to publish an answer)
# --------------------------------------------------------------------------
def build_adjacency(
    rooms: list[Room],
    doors: list[Door],
    blocked_extra: frozenset[str] = frozenset(),
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Directed room adjacency plus ``exit label -> rooms containing that exit``."""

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


def exit_transitions(
    rooms: list[Room],
    doors: list[Door],
    start: str,
    exit_label: str,
    blocked_extra: frozenset[str] = frozenset(),
) -> int:
    """Doors that must be passed to reach ``exit_label``; -1 when unreachable."""

    adjacency, exits = build_adjacency(rooms, doors, blocked_extra)
    distances = bfs_distances(adjacency, start)
    best: int | None = None
    for room_id in exits.get(exit_label, []):
        if room_id in distances:
            candidate = distances[room_id] + 1  # the exit door itself
            best = candidate if best is None else min(best, candidate)
    return -1 if best is None else best


def room_distances(
    rooms: list[Room],
    doors: list[Door],
    start: str,
    blocked_extra: frozenset[str] = frozenset(),
) -> dict[str, int]:
    adjacency, _exits = build_adjacency(rooms, doors, blocked_extra)
    return bfs_distances(adjacency, start)


def critical_door_ids(
    rooms: list[Room],
    doors: list[Door],
    start: str,
    exit_label: str,
) -> list[str]:
    """Interior doors whose single closure disconnects the start from the exit."""

    result: list[str] = []
    for door in doors:
        if door.kind != "internal" or door.state != "open":
            continue
        if exit_transitions(rooms, doors, start, exit_label, frozenset({door.id})) < 0:
            result.append(door.id)
    return sorted(result)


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
    node: str | None = target
    while node is not None:
        path.append(node)
        node = parents[node]
    return list(reversed(path))


# --------------------------------------------------------------------------
# Generator base class
# --------------------------------------------------------------------------
class BaseGenerator:
    """Builds scenes for one task type at one difficulty level.

    Subclasses implement :meth:`_build`, which must return a validated scene and
    its task query. Everything before that (floor partitioning, door placement,
    exits, staircases, distractors, blocked doors) is handled here so that the
    six task types share exactly one geometry implementation.
    """

    task_type: str = ""
    max_attempts: int = 40

    def __init__(
        self,
        difficulty: int,
        seed: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        if difficulty not in (1, 2, 3):
            raise ValueError(f"difficulty must be 1..3, got {difficulty}")
        self.difficulty = difficulty
        self.seed = seed
        self.config = config or load_difficulty_config()
        self.knobs = resolve_knobs(self.task_type, difficulty, self.config)
        self.rng = random.Random(seed)
        self._scene_id = ""
        self._attempt = 0
        #: Reasons why candidate scenes were discarded during the last call to
        #: :meth:`generate`. Public so the dataset builder can log them instead
        #: of silently hiding rejected candidates.
        self.attempt_failures: list[str] = []
        self._reset()

    # -- public API ---------------------------------------------------------
    def generate(self, scene_id: str) -> Built:
        """Generate one task, retrying internally until the contract holds."""

        self._scene_id = scene_id
        failures: list[str] = []
        self.attempt_failures = []
        for attempt in range(self.max_attempts):
            self._attempt = attempt
            self.rng = random.Random(
                self.seed * 1_000_003 + attempt * 104_729 + sum(map(ord, self.task_type))
            )
            self._reset()
            try:
                spec, query = self._build()
                question = render_question(self.task_type, spec, query, self.rng)
                self.attempt_failures = failures
                return Built(spec=spec, query=query, question=question)
            except RejectTask as exc:
                failures.append(f"attempt {attempt + 1}: {exc.reason}")
        raise RejectTask(
            f"{self.task_type}/d{self.difficulty}: no valid task in "
            f"{self.max_attempts} attempts; last failures={failures[-3:]}"
        )

    def _build(self) -> tuple[SceneSpec, dict[str, Any]]:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- state --------------------------------------------------------------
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

    def _next_door_id(self) -> str:
        self._door_index += 1
        return f"D{self._door_index}"

    def _grid(self) -> tuple[int, int]:
        return int(self.knobs["grid_width"]), int(self.knobs["grid_height"])

    def _make_floors(self, count: int) -> None:
        if count < 1:
            raise RejectTask("a scene needs at least one floor")
        width, height = self._grid()
        self._floors = [
            FloorPlan(index=index, label=f"Floor {index}", grid_width=width, grid_height=height)
            for index in range(count)
        ]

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
                room = Room(
                    id=f"F{floor.index}-{label}",
                    label=label,
                    floor=floor.index,
                    x0=float(rect.x0),
                    y0=float(rect.y0),
                    x1=float(rect.x1),
                    y1=float(rect.y1),
                )
                self._rect_of[room.id] = rect
                floor_rooms.append(room)
            self._rooms.extend(floor_rooms)
            per_floor.append(floor_rooms)
        return per_floor

    # -- doors --------------------------------------------------------------
    def _spanning_tree(
        self, node_count: int, pairs: list[tuple[int, int, tuple[str, float, int, int]]]
    ) -> list[tuple[int, int]]:
        adjacency: dict[int, list[int]] = {index: [] for index in range(node_count)}
        for i, j, _wall in pairs:
            adjacency[i].append(j)
            adjacency[j].append(i)
        start = self.rng.randrange(node_count)
        visited = {start}
        frontier = [start]
        edges: list[tuple[int, int]] = []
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
        used = self._used_cells.setdefault(a.floor, set())
        anchor = anchor_on_wall(self.rng, wall, used)
        if anchor is None:
            raise RejectTask("no free wall cell for an interior door")
        door = Door(
            id=self._next_door_id(),
            floor=a.floor,
            kind="internal",
            a_room=a.id,
            b_room=b.id,
            anchor=anchor,
        )
        self._doors.append(door)
        return door

    def _add_base_doors(self, per_floor: list[list[Room]]) -> None:
        """Random spanning tree per floor, plus ``extra_doors`` redundant doors."""

        extra = int(self.knobs["extra_doors"])
        for floor_rooms in per_floor:
            rects = [self._rect_of[room.id] for room in floor_rooms]
            pairs = all_pairs(rects)
            tree = self._spanning_tree(len(floor_rooms), pairs)
            used_pairs = {frozenset(pair) for pair in tree}
            for i, j in tree:
                self._add_internal_door(floor_rooms[i], floor_rooms[j])
            spare = [(i, j) for i, j, _wall in pairs if frozenset((i, j)) not in used_pairs]
            self.rng.shuffle(spare)
            for i, j in spare[:extra]:
                self._add_internal_door(floor_rooms[i], floor_rooms[j])

    @staticmethod
    def _exit_walls(rect: Rect, floor: FloorPlan) -> list[tuple[str, float, int, int]]:
        """Outer walls that may host an exit.

        The top wall is excluded on purpose: the renderer places the exit label
        just outside the wall, and the top margin is occupied by the floor title.
        """

        walls = []
        for wall in outer_wall_cells(rect, floor):
            kind, coord, _lo, _hi = wall
            if kind == "h" and abs(coord) < 1e-9:
                continue
            walls.append(wall)
        return walls

    def _add_exit(self, room: Room, label: str) -> Door:
        floor = self._floors[room.floor]
        walls = self._exit_walls(self._rect_of[room.id], floor)
        if not walls:
            raise RejectTask("exit room has no eligible outer wall")
        self.rng.shuffle(walls)
        used = self._used_cells.setdefault(room.floor, set())
        for wall in walls:
            anchor = anchor_on_wall(self.rng, wall, used)
            if anchor is None:
                continue
            door = Door(
                id=self._next_door_id(),
                floor=room.floor,
                kind="exit",
                a_room=room.id,
                exit_label=label,
                anchor=anchor,
            )
            self._doors.append(door)
            return door
        raise RejectTask("no free outer-wall cell for the exit")

    def _add_stairs(self, extra: int = 0) -> None:
        """One staircase per adjacent floor pair, plus ``extra`` alternatives."""

        per_pair = 1 + extra
        for lower_index in range(len(self._floors) - 1):
            lower_pool = [
                room
                for room in self._rooms
                if room.floor == lower_index and room.area >= 9 and room.id not in self._stair_rooms
            ]
            upper_pool = [
                room
                for room in self._rooms
                if room.floor == lower_index + 1
                and room.area >= 9
                and room.id not in self._stair_rooms
            ]
            if not lower_pool or not upper_pool:
                raise RejectTask("no room large enough for a staircase")
            self.rng.shuffle(lower_pool)
            self.rng.shuffle(upper_pool)

            # One staircase per room: two icons in the same corner would overlap
            # and make the plan unreadable.
            used_upper: set[str] = set()
            placed = 0
            for lower in lower_pool:
                if placed >= per_pair:
                    break
                option = next(
                    (room for room in upper_pool if room.id not in used_upper), None
                )
                if option is None:
                    break
                lower_rect = self._rect_of[lower.id]
                upper_rect = self._rect_of[option.id]
                self._doors.append(
                    Door(
                        id=self._next_door_id(),
                        floor=lower.floor,
                        kind="stair",
                        a_room=lower.id,
                        b_room=option.id,
                        anchor=(lower_rect.x1 - 0.55, lower_rect.y1 - 0.55),
                        b_anchor=(upper_rect.x1 - 0.55, upper_rect.y1 - 0.55),
                    )
                )
                used_upper.add(option.id)
                self._stair_rooms.update({lower.id, option.id})
                placed += 1
            if placed < per_pair:
                self._notes.append(
                    f"staircases between floors {lower_index}/{lower_index + 1}: {placed} of {per_pair}"
                )

    # -- scene decoration ---------------------------------------------------
    def _pick_exit_room(self, floor_index: int = 0) -> Room:
        floor = self._floors[floor_index]
        pool = [
            room
            for room in self._rooms
            if room.floor == floor_index and self._exit_walls(self._rect_of[room.id], floor)
        ]
        if not pool:
            raise RejectTask("no room has an eligible outer wall")
        return self.rng.choice(pool)

    def _pick_entry(
        self, floor_index: int = 0, exclude: frozenset[str] = frozenset()
    ) -> Room:
        pool = [
            room for room in self._rooms if room.floor == floor_index and room.id not in exclude
        ]
        if not pool:
            raise RejectTask("no candidate start room")
        return self.rng.choice(pool)

    def _doors_on_room(self, room_id: str) -> list[Door]:
        return [
            door
            for door in self._doors
            if door.kind != "exit" and room_id in (door.a_room, door.b_room)
        ]

    def _add_distractors(self, count: int, exclude_rooms: frozenset[str] = frozenset()) -> None:
        if count <= 0:
            return
        pool = [
            room for room in self._rooms if room.area >= 12 and room.id not in exclude_rooms
        ]
        if not pool:
            return
        for index in range(count):
            # A short tag (initial + index) stays legible even in a 3x4 room and
            # can never be mistaken for a room label (letters only, no digits).
            label = f"{self.rng.choice(DISTRACTOR_OBJECTS)[0]}{index + 1}"
            for _ in range(24):
                room = self.rng.choice(pool)
                anchor = interior_point(
                    self._rect_of[room.id],
                    self.rng.uniform(0.18, 0.28),
                    self.rng.uniform(0.78, 0.86),
                )
                if any(
                    points_close(anchor, door.anchor, 1.1)
                    for door in self._doors
                    if door.floor == room.floor
                ):
                    continue
                if any(points_close(anchor, other.anchor, 1.1) for other in self._distractors):
                    continue
                rotation = 90 if self.rng.random() < float(self.knobs["label_noise"]) else 0
                self._distractors.append(
                    Distractor(
                        id=f"OBJ{index + 1}",
                        label=label,
                        room_id=room.id,
                        anchor=anchor,
                        label_rotation=rotation,
                    )
                )
                break

    def _block_doors(
        self,
        count: int,
        entry: str,
        exit_label: str,
        protect: frozenset[str] = frozenset(),
    ) -> None:
        """Block up to ``count`` doors without ever cutting off the exit."""

        if count <= 0:
            return
        candidates = [
            door
            for door in self._doors
            if door.kind != "exit" and door.state == "open" and door.id not in protect
        ]
        self.rng.shuffle(candidates)
        blocked = 0
        for door in candidates:
            if blocked >= count:
                break
            marked = door.model_copy(update={"state": "blocked"})
            trial = [marked if other.id == door.id else other for other in self._doors]
            if exit_transitions(self._rooms, trial, entry, exit_label) < 0:
                continue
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
        candidates = [
            door
            for door in self._doors
            if door.kind == "internal" and door.state == "open" and not door.is_one_way
        ]
        self.rng.shuffle(candidates)
        for door in candidates[:count]:
            self._set_direction(door, self.rng.choice(["a_to_b", "b_to_a"]))

    # -- finalisation -------------------------------------------------------
    def _make_spec(self, entry_room: str) -> SceneSpec:
        return SceneSpec(
            scene_id=self._scene_id,
            task_type=self.task_type,  # type: ignore[arg-type]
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
        """Add distractors, then build the validated scene specification."""

        self._add_distractors(int(self.knobs["distractors"]), frozenset(self._stair_rooms))
        return self._make_spec(entry)
