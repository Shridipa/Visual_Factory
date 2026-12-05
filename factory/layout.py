from __future__ import annotations

import random
from dataclasses import dataclass

from .spec import EPS, FloorPlan


@dataclass(frozen=True)
class Rect:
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


def partition_floor(rng: random.Random, width: int, height: int, n_rooms: int, min_size: int = 3) -> list[Rect]:
    if n_rooms < 1:
        raise ValueError("n_rooms must be positive")
    if width < min_size or height < min_size:
        raise ValueError("floor too small for min_size")

    rects = [Rect(0, 0, width, height)]
    while len(rects) < n_rooms:
        splittable = [i for i, r in enumerate(rects) if r.width >= 2 * min_size or r.height >= 2 * min_size]
        if not splittable:
            break
        index = rng.choices(splittable, weights=[rects[i].area for i in splittable], k=1)[0]
        rect = rects[index]
        can_v, can_h = rect.width >= 2 * min_size, rect.height >= 2 * min_size
        vertical = (rect.width >= rect.height if rng.random() < 0.85 else rect.height > rect.width) if (can_v and can_h) else can_v
        if vertical:
            cut = rng.randint(rect.x0 + min_size, rect.x1 - min_size)
            split = [Rect(rect.x0, rect.y0, cut, rect.y1), Rect(cut, rect.y0, rect.x1, rect.y1)]
        else:
            cut = rng.randint(rect.y0 + min_size, rect.y1 - min_size)
            split = [Rect(rect.x0, rect.y0, rect.x1, cut), Rect(rect.x0, cut, rect.x1, rect.y1)]
        rects[index : index + 1] = split
    return rects


def shared_walls(a: Rect, b: Rect) -> tuple[str, float, int, int] | None:
    if a.x1 == b.x0 or b.x1 == a.x0:
        lo, hi = max(a.y0, b.y0), min(a.y1, b.y1)
        if hi - lo >= 1:
            return ("v", float(a.x1 if a.x1 == b.x0 else b.x1), lo, hi)
    if a.y1 == b.y0 or b.y1 == a.y0:
        lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
        if hi - lo >= 1:
            return ("h", float(a.y1 if a.y1 == b.y0 else b.y1), lo, hi)
    return None


def all_pairs(rects: list[Rect]) -> list[tuple[int, int, tuple[str, float, int, int]]]:
    return [
        (i, j, wall)
        for i, a in enumerate(rects)
        for j in range(i + 1, len(rects))
        if (wall := shared_walls(a, rects[j])) is not None
    ]


def anchor_on_wall(rng: random.Random, wall: tuple[str, float, int, int], used: set[tuple[str, float, int]]) -> tuple[float, float] | None:
    kind, coord, lo, hi = wall
    candidates = [lo + i for i in range(hi - lo) if (kind, coord, lo + i) not in used]
    if not candidates:
        return None
    if hi - lo >= 3:
        interior = [cell for cell in candidates if lo < cell < hi - 1]
        if interior:
            candidates = interior
    cell = rng.choice(candidates)
    used.add((kind, coord, cell))
    return (coord, cell + 0.5) if kind == "v" else (cell + 0.5, coord)


def outer_wall_cells(rect: Rect, floor: FloorPlan) -> list[tuple[str, float, int, int]]:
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
    return (rect.x0 + fx * rect.width, rect.y0 + fy * rect.height)


def points_close(a: tuple[float, float], b: tuple[float, float], tolerance: float) -> bool:
    return abs(a[0] - b[0]) <= tolerance + EPS and abs(a[1] - b[1]) <= tolerance + EPS
