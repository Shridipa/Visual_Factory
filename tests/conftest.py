"""Shared fixtures: small hand-built scenes with known ground truth.

Every fixture here is written by hand (not generated) so the solver tests assert
against answers that were reasoned out independently of the factory code.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable

import pytest

from factory.spec import Door, FloorPlan, Room, SceneSpec

GRID_WIDTH = 24
GRID_HEIGHT = 18


def floor(index: int = 0, width: int = GRID_WIDTH, height: int = GRID_HEIGHT) -> FloorPlan:
    return FloorPlan(index=index, label=f"Floor {index}", grid_width=width, grid_height=height)


def room(
    room_id: str,
    label: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    floor_index: int = 0,
) -> Room:
    return Room(
        id=room_id, label=label, floor=floor_index, x0=x0, y0=y0, x1=x1, y1=y1
    )


def internal(
    door_id: str,
    a: str,
    b: str,
    anchor: tuple[float, float],
    floor_index: int = 0,
    **kwargs: Any,
) -> Door:
    return Door(
        id=door_id,
        floor=floor_index,
        kind="internal",
        a_room=a,
        b_room=b,
        anchor=anchor,
        **kwargs,
    )


def exit_door(
    door_id: str,
    room_id: str,
    anchor: tuple[float, float],
    label: str = "E1",
    floor_index: int = 0,
) -> Door:
    return Door(
        id=door_id,
        floor=floor_index,
        kind="exit",
        a_room=room_id,
        exit_label=label,
        anchor=anchor,
    )


def stair(
    door_id: str,
    lower: str,
    upper: str,
    anchor: tuple[float, float],
    b_anchor: tuple[float, float],
    floor_index: int = 0,
) -> Door:
    return Door(
        id=door_id,
        floor=floor_index,
        kind="stair",
        a_room=lower,
        b_room=upper,
        anchor=anchor,
        b_anchor=b_anchor,
    )


def scene(
    rooms: Iterable[Room],
    doors: Iterable[Door],
    entry: str,
    *,
    floors: Iterable[FloorPlan] | None = None,
    task_type: str = "shortest_route",
    difficulty: int = 1,
    knobs: dict[str, Any] | None = None,
) -> SceneSpec:
    return SceneSpec(
        scene_id="fixture-scene",
        task_type=task_type,  # type: ignore[arg-type]
        seed=11,
        difficulty=difficulty,
        floors=list(floors) if floors is not None else [floor()],
        rooms=list(rooms),
        doors=list(doors),
        entry_room=entry,
        knobs=knobs or {"task_type": task_type, "difficulty": difficulty},
    )


# --------------------------------------------------------------------------
# 4-room ring: A-B / B-D / D-C / C-A plus an exit in D.
# Every interior door is redundant, so no single closure disconnects the exit.
# --------------------------------------------------------------------------
@pytest.fixture()
def cycle_spec() -> SceneSpec:
    rooms = [
        room("A", "A", 0, 0, 8, 9),
        room("B", "B", 8, 0, 16, 9),
        room("C", "C", 0, 9, 8, 18),
        room("D", "D", 8, 9, 16, 18),
    ]
    doors = [
        internal("D1", "A", "B", (8.0, 4.5)),
        internal("D2", "A", "C", (4.0, 9.0)),
        internal("D3", "B", "D", (12.0, 9.0)),
        internal("D4", "C", "D", (8.0, 13.5)),
        exit_door("E1", "D", (12.0, 18.0)),
    ]
    return scene(rooms, doors, "A")


# --------------------------------------------------------------------------
# Chain with one redundant loop: A is a dead end (D1 is its only door), while
# B-C is bypassed through B-D-C. Exactly one critical interior door: D1.
# --------------------------------------------------------------------------
@pytest.fixture()
def chain_spec() -> SceneSpec:
    rooms = [
        room("A", "A", 0, 0, 8, 9),
        room("B", "B", 8, 0, 16, 9),
        room("C", "C", 16, 0, 24, 9),
        room("D", "D", 8, 9, 24, 18),
    ]
    doors = [
        internal("D1", "A", "B", (8.0, 4.5)),
        internal("D2", "B", "C", (16.0, 4.5)),
        internal("D3", "B", "D", (12.0, 9.0)),
        internal("D4", "C", "D", (20.0, 9.0)),
        exit_door("E1", "D", (16.0, 18.0)),
    ]
    return scene(rooms, doors, "A")


# --------------------------------------------------------------------------
# Two floors. The only vertical link is the staircase D2 (A <-> C); rooms that
# merely share coordinates across floors (B and D) are NOT connected.
# --------------------------------------------------------------------------
@pytest.fixture()
def multi_floor_spec() -> SceneSpec:
    rooms = [
        room("A", "A", 0, 0, 10, 18, 0),
        room("B", "B", 10, 0, 24, 18, 0),
        room("C", "C", 0, 0, 10, 18, 1),
        room("D", "D", 10, 0, 24, 18, 1),
    ]
    doors = [
        internal("D1", "A", "B", (10.0, 9.0), 0),
        stair("D2", "A", "C", (9.0, 17.0), (9.0, 17.0), 0),
        internal("D3", "C", "D", (10.0, 9.0), 1),
        exit_door("E1", "D", (17.0, 18.0), "E1", 1),
    ]
    return scene(rooms, doors, "A", floors=[floor(0), floor(1)], task_type="multi_floor")


# --------------------------------------------------------------------------
# A single one-way door A -> B. The exit sits in A, so B is a trap.
# --------------------------------------------------------------------------
@pytest.fixture()
def directed_spec() -> SceneSpec:
    rooms = [
        room("A", "A", 0, 0, 12, 18),
        room("B", "B", 12, 0, 24, 18),
    ]
    doors = [
        internal("D1", "A", "B", (12.0, 9.0), direction="a_to_b"),
        exit_door("E1", "A", (6.0, 18.0)),
    ]
    return scene(rooms, doors, "A", task_type="one_way_doors")


@pytest.fixture()
def base_scene_dict() -> dict[str, Any]:
    """A mutable dict of a valid scene, for negative validation tests."""

    rooms = [
        room("A", "A", 0, 0, 8, 9),
        room("B", "B", 8, 0, 16, 9),
    ]
    doors = [
        internal("D1", "A", "B", (8.0, 4.5)),
        exit_door("E1", "B", (12.0, 0.0)),
    ]
    return scene(rooms, doors, "A").model_dump(mode="json")


@pytest.fixture()
def copy_dict():
    """Deep-copy helper so tests never mutate a shared fixture dict."""

    def _copy(data: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(data)

    return _copy
