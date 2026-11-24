"""Floor-plan geometry: rectangular partitioning and door anchor placement.

Rooms are produced by a randomised binary space partition (BSP) of the floor
grid, which yields realistic, non-overlapping rectangular rooms that tile the
floor. Adjacency is derived from shared walls, so geometry and connectivity
cannot drift apart: the generator only places a door where two rooms genuinely
share a wall.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .spec import EPS, FloorPlan


@dataclass(frozen=True)
class Rect:
    """Axis-aligned cell rectangle."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


def partition_floor(
    rng: random.Random,
    width: int,
    height: int,
    n_rooms: int,
    min_size: int = 3,
) -> list[Rect]:
    """Split a floor into ``n_rooms`` rectangles using a randomised BSP.

    Fewer rectangles than requested are returned if the floor cannot be split
    any further; callers treat that as a rejection.
    """

    if n_rooms < 1:
        raise ValueError("n_rooms must be positive")
    if width < min_size or height < min_size:
        raise ValueError("floor too small for min_size")

    rects = [Rect(0, 0, width, height)]
    while len(rects) < n_rooms:
        splittable = [
            i
            for i, r in enumerate(rects)
            if r.width >= 2 * min_size or r.height >= 2 * min_size
        ]
        if not splittable:
            break
        # Bias towards larger rooms so BSP output stays balanced.
        weights = [rects[i].area for i in splittable]
        index = rng.choices(splittable, weights=weights, k=1)[0]
        rect = rects[index]

        can_v = rect.width >= 2 * min_size
        can_h = rect.height >= 2 * min_size
        if can_v and can_h:
            vertical = rect.width >= rect.height if rng.random() < 0.85 else rect.height > rect.width
        else:
            vertical = can_v

        if vertical:
            cut = rng.randint(rect.x0 + min_size, rect.x1 - min_size)
            first, second = (
                Rect(rect.x0, rect.y0, cut, rect.y1),
                Rect(cut, rect.y0, rect.x1, rect.y1),
            )
        else:
            cut = rng.randint(rect.y0 + min_size, rect.y1 - min_size)
            first, second = (
                Rect(rect.x0, rect.y0, rect.x1, cut),
                Rect(rect.x0, cut, rect.x1, rect.y1),
            )
        rects[index : index + 1] = [first, second]

    return rects


def shared_walls(a: Rect, b: Rect) -> tuple[str, float, int, int] | None:
    """Wall shared by two rectangles: ``(orientation, coord, lo, hi)``.

    ``lo``/``hi`` are integer cell indices bounding the overlap, so a door can be
    placed *on a cell* of the wall.
    """

    if a.x1 == b.x0 or b.x1 == a.x0:
        x = a.x1 if a.x1 == b.x0 else b.x1
        lo, hi = max(a.y0, b.y0), min(a.y1, b.y1)
        if hi - lo >= 1:
            return ("v", float(x), lo, hi)
    if a.y1 == b.y0 or b.y1 == a.y0:
        y = a.y1 if a.y1 == b.y0 else b.y1
        lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
        if hi - lo >= 1:
            return ("h", float(y), lo, hi)
    return None


def all_pairs(rects: list[Rect]) -> list[tuple[int, int, tuple[str, float, int, int]]]:
    """Every wall-sharing pair of rectangles, with its shared wall."""

    pairs = []
    for i, a in enumerate(rects):
        for j in range(i + 1, len(rects)):
            wall = shared_walls(a, rects[j])
            if wall is not None:
                pairs.append((i, j, wall))
    return pairs


def anchor_on_wall(
    rng: random.Random,
    wall: tuple[str, float, int, int],
    used: set[tuple[str, float, int]],
) -> tuple[float, float] | None:
    """Choose a free cell on ``wall`` and return the door anchor.

    A cell is ``(orientation, wall coordinate, integer cell index)``; two doors
    may never share a cell.
    """

    kind, coord, lo, hi = wall
    candidates = [lo + i for i in range(hi - lo) if (kind, coord, lo + i) not in used]
    if not candidates:
        return None
    cell = rng.choice(candidates)
    used.add((kind, coord, cell))
    if kind == "v":
        return (coord, cell + 0.5)
    return (cell + 0.5, coord)


def outer_wall_cells(
    rect: Rect, floor: FloorPlan
) -> list[tuple[str, float, int, int]]:
    """Outer wall segments of ``rect`` with integer cell bounds."""

    walls: list[tuple[str, float, int, int]] = []
    if rect.x0 == 0:
        walls.append(("v", 0.0, rect.y0, rect.y1))
    if rect.x1 == floor.grid_width:
        walls.append(("v", float(floor.grid_width), rect.y0, rect.y1))
    if rect.y0 == 0:
        walls.append(("h", 0.0, rect.x0, rect.x1))
    if rect.y1 == floor.grid_height:
        walls.append(("h", float(floor.grid_height), rect.x0, rect.x1))
    return walls


def interior_point(rect: Rect, fx: float, fy: float) -> tuple[float, float]:
    """Point at fractional position inside a rectangle (0..1)."""

    return (rect.x0 + fx * rect.width, rect.y0 + fy * rect.height)


def points_close(a: tuple[float, float], b: tuple[float, float], tolerance: float) -> bool:
    return abs(a[0] - b[0]) <= tolerance + EPS and abs(a[1] - b[1]) <= tolerance + EPS
