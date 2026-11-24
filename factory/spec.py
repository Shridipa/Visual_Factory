"""Scene specification: the single source of truth for a generated task.

Every artefact produced by the factory (rendered image, question, ground-truth
answer, validation record) is derived from a :class:`SceneSpec`. The
specification encodes the floor-plan geometry, the traversable connections, the
task's semantic query and the difficulty knobs that produced it.

Design rules enforced here (see ``docs/ML_ARCHITECTURE.md``):

* A door that is drawn must correspond to a valid graph connection, and every
  connection must have a visual representation. Doors carry an explicit anchor
  point and, for internal doors, that anchor must lie on the wall the two rooms
  actually share.
* Rooms on different floors are *never* connected by coordinate coincidence,
  only by an explicit staircase door.
* Identifiers and labels are unique, so a question can name a room unambiguously.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SPEC_VERSION = "1.0.0"
GENERATOR_VERSION = "1.0.0"

EPS = 1e-9

TaskType = Literal[
    "shortest_route",
    "blocked_door",
    "critical_door",
    "reachable_rooms",
    "one_way_doors",
    "multi_floor",
]

TASK_TYPES: tuple[str, ...] = (
    "shortest_route",
    "blocked_door",
    "critical_door",
    "reachable_rooms",
    "one_way_doors",
    "multi_floor",
)

TASK_PREFIX: dict[str, str] = {
    "shortest_route": "route",
    "blocked_door": "block",
    "critical_door": "crit",
    "reachable_rooms": "reach",
    "one_way_doors": "oneway",
    "multi_floor": "multi",
}


class SceneValidationError(ValueError):
    """Raised when a scene specification violates the scene contract."""


class FloorPlan(BaseModel):
    """One floor of the building: an index plus the logical grid it lives on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    label: str = Field(min_length=1)
    grid_width: int = Field(ge=8)
    grid_height: int = Field(ge=8)


class Room(BaseModel):
    """Axis-aligned rectangular room expressed in floor-grid cells."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    label: str = Field(min_length=1, max_length=4)
    floor: int = Field(ge=0)
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def contains(self, point: tuple[float, float], margin: float = 0.0) -> bool:
        px, py = point
        return (
            self.x0 + margin - EPS <= px <= self.x1 - margin + EPS
            and self.y0 + margin - EPS <= py <= self.y1 - margin + EPS
        )


class Distractor(BaseModel):
    """Labelled object drawn inside a room. Never a room, never traversable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    label: str = Field(min_length=1, max_length=18)
    room_id: str
    anchor: tuple[float, float]
    label_rotation: int = Field(default=0, ge=0, le=90)


class Door(BaseModel):
    """A physical opening.

    ``kind``
        * ``internal`` -- between two rooms on the same floor.
        * ``exit``     -- between a room and the outside world (emergency exit).
        * ``stair``    -- a staircase between rooms on adjacent floors.

    ``direction`` is ``both`` for an ordinary door. ``a_to_b`` / ``b_to_a``
    encode a one-way door; the rendered arrow must agree with this field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    floor: int = Field(ge=0)
    kind: Literal["internal", "exit", "stair"]
    a_room: str
    b_room: str | None = None
    exit_label: str | None = Field(default=None, pattern=r"^E\d+$")
    state: Literal["open", "blocked"] = "open"
    direction: Literal["both", "a_to_b", "b_to_a"] = "both"
    anchor: tuple[float, float]
    b_anchor: tuple[float, float] | None = None

    @property
    def is_one_way(self) -> bool:
        return self.direction != "both"

    @property
    def cell_key(self) -> tuple[int, float, float]:
        """Approximate grid cell of the anchor, used for overlap checks."""
        return (self.floor, round(self.anchor[0] * 2) / 2, round(self.anchor[1] * 2) / 2)

    @model_validator(mode="after")
    def _kind_consistency(self) -> "Door":
        if self.kind == "exit":
            if self.b_room is not None:
                raise ValueError(f"{self.id}: exit door must not have a b_room")
            if self.exit_label is None:
                raise ValueError(f"{self.id}: exit door requires exit_label")
            if self.is_one_way:
                raise ValueError(f"{self.id}: exit door cannot be one-way")
        else:
            if self.b_room is None:
                raise ValueError(f"{self.id}: {self.kind} door requires b_room")
            if self.exit_label is not None:
                raise ValueError(f"{self.id}: only exit doors carry exit_label")
        if self.kind == "stair" and self.b_anchor is None:
            raise ValueError(f"{self.id}: staircase requires b_anchor on the upper floor")
        if self.kind == "internal" and self.b_anchor is not None:
            raise ValueError(f"{self.id}: internal door must not carry b_anchor")
        return self


class SceneSpec(BaseModel):
    """Complete, validated description of one floor-plan scene."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    task_type: TaskType
    seed: int
    spec_version: str = SPEC_VERSION
    generator_version: str = GENERATOR_VERSION
    difficulty: int = Field(ge=1, le=3)
    floors: list[FloorPlan] = Field(min_length=1)
    rooms: list[Room] = Field(min_length=2)
    doors: list[Door] = Field(min_length=1)
    entry_room: str
    distractors: list[Distractor] = Field(default_factory=list)
    knobs: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_contract(self) -> "SceneSpec":
        problems = scene_problems(self)
        if problems:
            raise ValueError("; ".join(problems[:12]))
        return self

    # -- convenience accessors (pure lookups, no semantics) ------------------
    @property
    def floors_map(self) -> dict[int, FloorPlan]:
        return {floor.index: floor for floor in self.floors}

    @property
    def rooms_map(self) -> dict[str, Room]:
        return {room.id: room for room in self.rooms}

    @property
    def doors_map(self) -> dict[str, Door]:
        return {door.id: door for door in self.doors}

    @property
    def exit_doors(self) -> list[Door]:
        return [door for door in self.doors if door.kind == "exit"]

    @property
    def exit_labels(self) -> list[str]:
        return [door.exit_label for door in self.exit_doors if door.exit_label]

    def room(self, room_id: str) -> Room:
        return self.rooms_map[room_id]

    def door(self, door_id: str) -> Door:
        return self.doors_map[door_id]

    def exit_door(self, exit_label: str) -> Door:
        for door in self.exit_doors:
            if door.exit_label == exit_label:
                return door
        raise KeyError(f"no exit labelled {exit_label}")

    def rooms_of_floor(self, floor: int) -> list[Room]:
        return [room for room in self.rooms if room.floor == floor]

    def label_of(self, room_id: str) -> str:
        return self.rooms_map[room_id].label


# --------------------------------------------------------------------------
# Geometry helpers (shared by the generators, the renderer and validation)
# --------------------------------------------------------------------------
def shared_wall(a: Room, b: Room) -> tuple[str, float, float, float] | None:
    """Return the wall shared by two rooms.

    Result is ``("v", x, y_lo, y_hi)`` for a vertical wall or
    ``("h", y, x_lo, x_hi)`` for a horizontal one, or ``None`` if the rooms do
    not share a wall of positive length on the same floor.
    """

    if a.floor != b.floor:
        return None
    if abs(a.x1 - b.x0) < EPS or abs(b.x1 - a.x0) < EPS:
        x = a.x1 if abs(a.x1 - b.x0) < EPS else b.x1
        lo, hi = max(a.y0, b.y0), min(a.y1, b.y1)
        if hi - lo > EPS:
            return ("v", float(x), float(lo), float(hi))
    if abs(a.y1 - b.y0) < EPS or abs(b.y1 - a.y0) < EPS:
        y = a.y1 if abs(a.y1 - b.y0) < EPS else b.y1
        lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
        if hi - lo > EPS:
            return ("h", float(y), float(lo), float(hi))
    return None


def anchor_on_wall(wall: tuple[str, float, float, float], anchor: tuple[float, float]) -> bool:
    """True when ``anchor`` lies on the given wall segment."""

    kind, coord, lo, hi = wall
    ax, ay = anchor
    if kind == "v":
        return abs(ax - coord) < EPS and lo - EPS <= ay <= hi + EPS
    return abs(ay - coord) < EPS and lo - EPS <= ax <= hi + EPS


def outer_walls(room: Room, floor: FloorPlan) -> list[tuple[str, float, float, float]]:
    """Outer boundary segments of ``room`` that coincide with the floor border."""

    walls: list[tuple[str, float, float, float]] = []
    if abs(room.x0) < EPS:
        walls.append(("v", 0.0, room.y0, room.y1))
    if abs(room.x1 - floor.grid_width) < EPS:
        walls.append(("v", float(floor.grid_width), room.y0, room.y1))
    if abs(room.y0) < EPS:
        walls.append(("h", 0.0, room.x0, room.x1))
    if abs(room.y1 - floor.grid_height) < EPS:
        walls.append(("h", float(floor.grid_height), room.x0, room.x1))
    return walls


def _rect_overlap(a: Room, b: Room) -> bool:
    return min(a.x1, b.x1) - max(a.x0, b.x0) > EPS and min(a.y1, b.y1) - max(a.y0, b.y0) > EPS


def scene_problems(spec: SceneSpec) -> list[str]:
    """Return every structural problem found in ``spec`` (empty means valid)."""

    problems: list[str] = []
    floors = spec.floors_map
    if len(floors) != len(spec.floors):
        problems.append("duplicate floor indices")
    if sorted(floors) != list(range(len(spec.floors))):
        problems.append("floor indices must be contiguous from 0")

    room_ids = [room.id for room in spec.rooms]
    if len(set(room_ids)) != len(room_ids):
        problems.append("duplicate room ids")
    labels = [room.label for room in spec.rooms]
    if len(set(labels)) != len(labels):
        problems.append("duplicate room labels (questions would be ambiguous)")

    for room in spec.rooms:
        floor = floors.get(room.floor)
        if floor is None:
            problems.append(f"room {room.id} references unknown floor {room.floor}")
            continue
        if room.x1 <= room.x0 or room.y1 <= room.y0:
            problems.append(f"room {room.id} has non-positive size")
        if room.x0 < -EPS or room.y0 < -EPS:
            problems.append(f"room {room.id} starts outside the grid")
        if room.x1 > floor.grid_width + EPS or room.y1 > floor.grid_height + EPS:
            problems.append(f"room {room.id} exceeds grid {floor.grid_width}x{floor.grid_height}")

    by_floor: dict[int, list[Room]] = {}
    for room in spec.rooms:
        by_floor.setdefault(room.floor, []).append(room)
    for floor_index, floor_rooms in by_floor.items():
        for i, a in enumerate(floor_rooms):
            for b in floor_rooms[i + 1 :]:
                if _rect_overlap(a, b):
                    problems.append(f"rooms {a.id} and {b.id} overlap on floor {floor_index}")

    room_lookup = spec.rooms_map
    floor_lookup = floors
    door_ids = [door.id for door in spec.doors]
    if len(set(door_ids)) != len(door_ids):
        problems.append("duplicate door ids")

    seen_cells: set[tuple[int, float, float]] = set()
    exit_labels: list[str] = []
    for door in spec.doors:
        if door.a_room not in room_lookup:
            problems.append(f"door {door.id} references unknown room {door.a_room}")
            continue
        if door.kind == "exit":
            exit_labels.append(door.exit_label or "")
            room = room_lookup[door.a_room]
            floor = floor_lookup.get(room.floor)
            if floor is None:
                continue
            if not any(anchor_on_wall(wall, door.anchor) for wall in outer_walls(room, floor)):
                problems.append(f"exit {door.exit_label} is not on an outer wall of {room.id}")
            continue

        assert door.b_room is not None
        if door.b_room not in room_lookup:
            problems.append(f"door {door.id} references unknown room {door.b_room}")
            continue
        a = room_lookup[door.a_room]
        b = room_lookup[door.b_room]
        if a.id == b.id:
            problems.append(f"door {door.id} connects {a.id} to itself")
        if door.kind == "internal":
            if a.floor != b.floor:
                problems.append(f"internal door {door.id} spans floors {a.floor}/{b.floor}")
            wall = shared_wall(a, b)
            if wall is None:
                problems.append(f"door {door.id} joins rooms that share no wall")
            elif not anchor_on_wall(wall, door.anchor):
                problems.append(f"door {door.id} anchor is not on the shared wall")
        elif door.kind == "stair":
            if abs(a.floor - b.floor) != 1:
                problems.append(f"staircase {door.id} must connect adjacent floors")
            if not a.contains(door.anchor, margin=0.0):
                problems.append(f"staircase {door.id} anchor outside {a.id}")
            assert door.b_anchor is not None
            if not b.contains(door.b_anchor, margin=0.0):
                problems.append(f"staircase {door.id} b_anchor outside {b.id}")

        cell = door.cell_key
        if cell in seen_cells:
            problems.append(f"door {door.id} overlaps another door at cell {cell[1:]}")
        seen_cells.add(cell)

    if len(set(exit_labels)) != len(exit_labels):
        problems.append("duplicate exit labels")
    if not exit_labels:
        problems.append("scene has no emergency exit")
    if len(exit_labels) > 2:
        problems.append("at most two exits are supported by the question contract")

    if spec.entry_room not in room_lookup:
        problems.append(f"entry room {spec.entry_room} does not exist")

    for distractor in spec.distractors:
        room = room_lookup.get(distractor.room_id)
        if room is None:
            problems.append(f"distractor {distractor.id} references unknown room")
            continue
        if not room.contains(distractor.anchor, margin=0.1):
            problems.append(f"distractor {distractor.id} is outside {room.id}")

    return problems


def validate_scene_dict(data: dict[str, Any]) -> SceneSpec:
    """Validate a raw dict, converting pydantic errors into a clear exception."""

    try:
        return SceneSpec.model_validate(data)
    except ValidationError as exc:  # pragma: no cover - passthrough formatting
        raise SceneValidationError(str(exc)) from exc


# --------------------------------------------------------------------------
# Task queries
# --------------------------------------------------------------------------
class QueryBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    start_room: str


class ShortestRouteQuery(QueryBase):
    exit_label: str


class BlockedDoorQuery(QueryBase):
    exit_label: str
    door_id: str


class CriticalDoorQuery(QueryBase):
    exit_label: str
    mode: Literal["count", "label"] = "count"


class ReachableRoomsQuery(QueryBase):
    max_transitions: int = Field(ge=0)


class OneWayQuery(QueryBase):
    exit_label: str


class MultiFloorQuery(QueryBase):
    exit_label: str


QUERY_MODELS: dict[str, type[QueryBase]] = {
    "shortest_route": ShortestRouteQuery,
    "blocked_door": BlockedDoorQuery,
    "critical_door": CriticalDoorQuery,
    "reachable_rooms": ReachableRoomsQuery,
    "one_way_doors": OneWayQuery,
    "multi_floor": MultiFloorQuery,
}


def parse_query(task_type: str, query: dict[str, Any]) -> QueryBase:
    model = QUERY_MODELS[task_type]
    return model.model_validate(query)


def query_problems(spec: SceneSpec, task_type: str, query: dict[str, Any]) -> list[str]:
    """Semantic checks tying a query to its scene."""

    problems: list[str] = []
    try:
        parsed = parse_query(task_type, query)
    except ValidationError as exc:
        return [f"invalid query: {exc.errors()[0].get('msg', 'bad query')}"]

    if parsed.start_room not in spec.rooms_map:
        problems.append(f"query references unknown start room {parsed.start_room}")
    elif spec.entry_room != parsed.start_room:
        problems.append("query start room differs from the scene entry room")

    exit_label = getattr(parsed, "exit_label", None)
    if exit_label is not None and exit_label not in spec.exit_labels:
        problems.append(f"query references unknown exit {exit_label}")

    door_id = getattr(parsed, "door_id", None)
    if door_id is not None:
        door = spec.doors_map.get(door_id)
        if door is None:
            problems.append(f"query references unknown door {door_id}")
        elif door.kind != "internal":
            problems.append("hypothetical closure must target an interior door")
        elif door.state != "open":
            problems.append("hypothetical closure must target a currently open door")

    if task_type == "reachable_rooms":
        assert isinstance(parsed, ReachableRoomsQuery)
        if parsed.max_transitions > len(spec.rooms):
            problems.append("max_transitions exceeds the number of rooms")

    if task_type == "critical_door":
        assert isinstance(parsed, CriticalDoorQuery)
        if spec.task_type != "critical_door":
            problems.append("scene task type mismatch")

    return problems
