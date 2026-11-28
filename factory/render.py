from __future__ import annotations

import io
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .spec import EPS, Distractor, Door, Room, SceneSpec, shared_wall

CELL = 32
PAD = 50
FLOOR_TITLE_H = 30
FLOOR_GAP = 28
LEGEND_PAD = 14
LEGEND_ROW_H = 26

WHITE = (255, 255, 255)
WALL = (32, 37, 45)
ROOM_FILLS = ((247, 249, 252), (238, 243, 249))
LABEL_FILL = (28, 32, 38)
DOOR_COLOR = (72, 82, 98)
DOOR_BADGE_BG = (255, 253, 242)
DOOR_BADGE_BORDER = (68, 78, 96)
DOOR_BADGE_TEXT = (18, 24, 34)
DOOR_TICK_COLOR = (92, 102, 120)
BLOCKED = (205, 32, 32)
BLOCKED_BG = (255, 236, 236)
ONE_WAY = (18, 82, 200)
EXIT_COLOR = (0, 128, 72)
STAIR_COLOR = (96, 62, 168)
OBJECT_COLOR = (118, 94, 58)
LEGEND_BG = (252, 252, 253)
LEGEND_TEXT = (50, 54, 60)

OBJECT_RADIUS = 5
OBJECT_LABEL_SIZE = 9
DOOR_LABEL_SIZE = 12
EXIT_LABEL_SIZE = 13
STAIR_LABEL_SIZE = 11
LEGEND_TEXT_SIZE = 11
BADGE_PAD_X = 4
BADGE_PAD_Y = 3
MAX_BADGE_DIST_PX = 44.0
HIGH_CONF_BADGE_DIST_PX = 34.0


@dataclass(frozen=True)
class DoorSymbolInfo:
    door_id: str
    floor: int
    kind: str
    state: str
    is_one_way: bool
    vertical: bool
    anchor_px: tuple[int, int]
    direction_vec: tuple[float, float] | None
    gap_box: tuple[int, int, int, int]
    arrow_box: tuple[int, int, int, int] | None
    arrow_probe_dst: tuple[int, int, int, int] | None
    arrow_probe_opp: tuple[int, int, int, int] | None
    exit_label_box: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class DoorBadgeLayout:
    door_id: str
    floor: int
    room_id: str
    door_anchor_px: tuple[int, int]
    badge_box: tuple[int, int, int, int]
    text_box: tuple[int, int, int, int]
    tick_line: tuple[int, int, int, int]
    distance_px: float
    nearest_other_door_distance_px: float | None


@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=max(6, int(size)))


def text_size(text: str, size: int) -> tuple[int, int]:
    left, top, right, bottom = _font(size).getbbox(text)
    return right - left, bottom - top


def fit_font_size(text: str, max_width: int, max_height: int, max_size: int = 30, min_size: int = 9) -> int | None:
    for size in range(max_size, min_size - 1, -1):
        width, height = text_size(text, size)
        if width <= max_width and height <= max_height:
            return size
    return None


def room_label_style(room: Room) -> tuple[int, int, int, int, int] | None:
    width_px, height_px = room.width * CELL, room.height * CELL
    size = fit_font_size(room.label, int(width_px) - 16, int(height_px) - 16, max_size=28, min_size=10)
    if size is None:
        return None
    width, height = text_size(room.label, size)
    return size, int(width_px // 2), int(height_px // 2), width, height


def _room_label_box_local(room: Room) -> tuple[int, int, int, int] | None:
    style = room_label_style(room)
    if style is None:
        return None
    _size, cx, cy, width, height = style
    return (cx - width // 2 - 2, cy - height // 2 - 2, cx + width // 2 + 2, cy + height // 2 + 2)


def _shift_box(box: tuple[int, int, int, int], dx: int, dy: int) -> tuple[int, int, int, int]:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _room_label_box_floor(room: Room) -> tuple[int, int, int, int] | None:
    box = _room_label_box_local(room)
    return None if box is None else _shift_box(box, round(room.x0 * CELL), round(room.y0 * CELL))


def distractor_boxes(room: Room, distractor: Distractor) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    x = (distractor.anchor[0] - room.x0) * CELL
    y = (distractor.anchor[1] - room.y0) * CELL
    icon = (int(x - OBJECT_RADIUS), int(y - OBJECT_RADIUS), int(x + OBJECT_RADIUS), int(y + OBJECT_RADIUS))
    width, height = text_size(distractor.label, OBJECT_LABEL_SIZE)
    if distractor.label_rotation % 180 == 90:
        width, height = height, width
    left, top = int(x + OBJECT_RADIUS + 3), int(y - height / 2)
    return icon, (left, top, left + width, top + height)


def stair_labels(spec: SceneSpec) -> dict[str, str]:
    return {door.id: f"S{i}" for i, door in enumerate((d for d in spec.doors if d.kind == "stair"), start=1)}


def stair_boxes(room: Room, anchor: tuple[float, float]) -> tuple[int, int, int, int]:
    half = 0.46 * CELL
    x, y = (anchor[0] - room.x0) * CELL, (anchor[1] - room.y0) * CELL
    return (int(x - half), int(y - half), int(x + half), int(y + half))


def _union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _inflate(box: tuple[int, int, int, int], pad: int) -> tuple[int, int, int, int]:
    return (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > 1 and min(a[3], b[3]) - max(a[1], b[1]) > 1


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def floor_offsets(spec: SceneSpec) -> dict[int, tuple[int, int]]:
    floors = spec.floors
    max_width = max(floor.grid_width for floor in floors)
    offsets: dict[int, tuple[int, int]] = {}
    y = PAD
    for floor in floors:
        offsets[floor.index] = (PAD + (max_width - floor.grid_width) * CELL // 2, y + FLOOR_TITLE_H)
        y += FLOOR_TITLE_H + floor.grid_height * CELL + FLOOR_GAP
    return offsets


def expected_canvas_size(spec: SceneSpec) -> tuple[int, int]:
    floors = spec.floors
    width = PAD * 2 + max(floor.grid_width for floor in floors) * CELL
    blocks = [FLOOR_TITLE_H + floor.grid_height * CELL for floor in floors]
    plan_h = PAD + sum(blocks) + FLOOR_GAP * (len(floors) - 1) + PAD
    return width, plan_h + LEGEND_PAD * 2 + len(_legend_rows(spec, width)) * LEGEND_ROW_H


def _internal_direction_vec(spec: SceneSpec, door: Door) -> tuple[float, float]:
    assert door.b_room is not None
    first, second = spec.room(door.a_room), spec.room(door.b_room)
    wall = shared_wall(first, second)
    if wall is not None:
        if wall[0] == "v":
            dx, dy = (1.0, 0.0) if second.x0 >= first.x1 - EPS else (-1.0, 0.0)
        else:
            dx, dy = (0.0, 1.0) if second.y0 >= first.y1 - EPS else (0.0, -1.0)
    else:
        raw_dx, raw_dy = second.centroid[0] - first.centroid[0], second.centroid[1] - first.centroid[1]
        dx, dy = ((1.0 if raw_dx >= 0 else -1.0), 0.0) if abs(raw_dx) >= abs(raw_dy) else (0.0, (1.0 if raw_dy >= 0 else -1.0))
    return (-dx, -dy) if door.direction == "b_to_a" else (dx, dy)


def door_symbol_info(spec: SceneSpec) -> dict[str, DoorSymbolInfo]:
    infos: dict[str, DoorSymbolInfo] = {}
    for door in spec.doors:
        if door.kind == "stair":
            continue
        ax, ay = door.anchor
        px, py = round(ax * CELL), round(ay * CELL)
        vertical = abs(ax - round(ax)) < 1e-6
        if door.kind == "exit":
            gap_box = (px - 6, py - 12, px + 6, py + 12) if vertical else (px - 12, py - 6, px + 12, py + 6)
            floor = spec.floors_map[spec.room(door.a_room).floor]
            ew, eh = text_size(door.exit_label or "", EXIT_LABEL_SIZE)
            ex, ey = (px - 20, py) if abs(ax) < 1e-6 else ((px + 20, py) if abs(ax - floor.grid_width) < 1e-6 else (px, py + 19))
            exit_box = (int(ex - ew / 2 - 2), int(ey - eh / 2 - 2), int(ex + ew / 2 + 2), int(ey + eh / 2 + 2))
            infos[door.id] = DoorSymbolInfo(door.id, door.floor, "exit", door.state, False, vertical, (px, py), None, gap_box, None, None, None, exit_box)
            continue

        pad_a, pad_b = (8, 11) if door.state == "blocked" else (6, 11)
        gap_box = (px - pad_a, py - pad_b, px + pad_a, py + pad_b) if vertical else (px - pad_b, py - pad_a, px + pad_b, py + pad_a)
        vec = arrow_box = probe_dst = probe_opp = None
        if door.is_one_way:
            dx, dy = _internal_direction_vec(spec, door)
            vec = (dx, dy)
            if abs(dx) > 0.5:
                s = int(math.copysign(1, dx))
                ax0, ax1 = sorted((px + s * 2, px + s * 25))
                arrow_box = (ax0 - 2, py - 7, ax1 + 2, py + 7)
                px0, px1 = sorted((px + s * 7, px + s * 27))
                ox0, ox1 = sorted((px - s * 7, px - s * 27))
                probe_dst, probe_opp = (px0, py - 7, px1, py + 7), (ox0, py - 7, ox1, py + 7)
            else:
                s = int(math.copysign(1, dy))
                ay0, ay1 = sorted((py + s * 2, py + s * 25))
                arrow_box = (px - 7, ay0 - 2, px + 7, ay1 + 2)
                py0, py1 = sorted((py + s * 7, py + s * 27))
                oy0, oy1 = sorted((py - s * 7, py - s * 27))
                probe_dst, probe_opp = (px - 7, py0, px + 7, py1), (px - 7, oy0, px + 7, oy1)
        infos[door.id] = DoorSymbolInfo(door.id, door.floor, "internal", door.state, door.is_one_way, vertical, (px, py), vec, gap_box, arrow_box, probe_dst, probe_opp, None)
    return infos


def _nearest_point_on_box(box: tuple[int, int, int, int], target: tuple[int, int]) -> tuple[int, int]:
    return (max(box[0], min(box[2], target[0])), max(box[1], min(box[3], target[1])))


def _room_extras(room: Room, spec: SceneSpec, stairs: dict[str, str], label_prefix: bool) -> list[tuple[str, tuple[int, int, int, int]]]:
    items: list[tuple[str, tuple[int, int, int, int]]] = []
    for dist in spec.distractors:
        if dist.room_id == room.id:
            icon, tbox = distractor_boxes(room, dist)
            lbl = f"object '{dist.label}'" if label_prefix else f"object {dist.label}"
            items.append((lbl, _union(icon, tbox)))
    for door in spec.doors:
        if door.kind != "stair":
            continue
        anchor = door.anchor if door.a_room == room.id else (door.b_anchor if door.b_room == room.id else None)
        if anchor is not None:
            items.append((f"staircase {stairs[door.id]}", stair_boxes(room, anchor)))
    return items


def _floor_static_obstacles(spec: SceneSpec, floor_index: int, sym_infos: dict[str, DoorSymbolInfo]) -> list[tuple[str, tuple[int, int, int, int]]]:
    obstacles: list[tuple[str, tuple[int, int, int, int]]] = []
    stairs = stair_labels(spec)
    for room in spec.rooms_of_floor(floor_index):
        rbox = _room_label_box_floor(room)
        if rbox is not None:
            obstacles.append((f"room {room.label}", rbox))
        rx0, ry0 = round(room.x0 * CELL), round(room.y0 * CELL)
        obstacles.extend((lbl, _shift_box(box, rx0, ry0)) for lbl, box in _room_extras(room, spec, stairs, False))
    for door in spec.doors:
        if door.floor != floor_index or door.kind == "stair":
            continue
        info = sym_infos[door.id]
        obstacles.append((f"door {door.id} symbol", _inflate(info.gap_box, 1)))
        if info.arrow_box is not None:
            obstacles.append((f"door {door.id} arrow", _inflate(info.arrow_box, 2)))
    return obstacles


def _candidate_badge_slots(spec: SceneSpec, door: Door, info: DoorSymbolInfo, obstacles: list[tuple[str, tuple[int, int, int, int]]]) -> list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]]:
    assert door.b_room is not None
    room_a, room_b = spec.room(door.a_room), spec.room(door.b_room)
    tw, th = text_size(door.id, DOOR_LABEL_SIZE)
    bw, bh = tw + 2 * BADGE_PAD_X, th + 2 * BADGE_PAD_Y
    px, py = info.anchor_px

    if info.vertical:
        first = room_a if room_a.x1 <= room_b.x0 + EPS else room_b
        second = room_b if first.id == room_a.id else room_a
        flip = info.direction_vec[0] <= 0 if info.direction_vec is not None else second.width > first.width
        gap_half = (info.gap_box[2] - info.gap_box[0]) / 2.0
    else:
        first = room_a if room_a.y1 <= room_b.y0 + EPS else room_b
        second = room_b if first.id == room_a.id else room_a
        flip = info.direction_vec[1] <= 0 if info.direction_vec is not None else second.height > first.height
        gap_half = (info.gap_box[3] - info.gap_box[1]) / 2.0
    sides = [(1, second), (-1, first)] if flip else [(-1, first), (1, second)]

    candidates: list[tuple[float, str, tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    for pg in (3, 12, 22):
        for sign, sroom in sides:
            rx0, ry0 = round(sroom.x0 * CELL) + 3, round(sroom.y0 * CELL) + 3
            rx1, ry1 = round(sroom.x1 * CELL) - 3, round(sroom.y1 * CELL) - 3
            for ash in (0, -14, 14, -22, 22):
                cx, cy = (px + sign * (gap_half + pg + bw / 2.0), py + ash) if info.vertical else (px + ash, py + sign * (gap_half + pg + bh / 2.0))
                x0, y0 = round(cx - bw / 2.0), round(cy - bh / 2.0)
                x1, y1 = x0 + bw, y0 + bh
                if info.vertical:
                    if y0 < ry0:
                        y0, y1 = ry0, ry0 + bh
                    elif y1 > ry1:
                        y1, y0 = ry1, ry1 - bh
                else:
                    if x0 < rx0:
                        x0, x1 = rx0, rx0 + bw
                    elif x1 > rx1:
                        x1, x0 = rx1, rx1 - bw
                if x0 < rx0 or x1 > rx1 or y0 < ry0 or y1 > ry1:
                    continue
                badge_box = (x0, y0, x1, y1)
                if badge_box in seen_boxes:
                    continue
                seen_boxes.add(badge_box)
                bcx, bcy = _box_center(badge_box)
                dist = math.hypot(bcx - px, bcy - py)
                if dist > MAX_BADGE_DIST_PX or any(_overlaps(badge_box, ob_box) for _name, ob_box in obstacles):
                    continue
                text_box = (x0 + BADGE_PAD_X, y0 + BADGE_PAD_Y, x0 + BADGE_PAD_X + tw, y0 + BADGE_PAD_Y + th)
                arrow_penalty = 18.0 if (info.direction_vec is not None and (bcx - px) * info.direction_vec[0] + (bcy - py) * info.direction_vec[1] > 0) else 0.0
                candidates.append((dist + arrow_penalty, sroom.id, badge_box, text_box))

    candidates.sort(key=lambda item: item[0])
    return [(rid, b, tb) for _score, rid, b, tb in candidates]


def _can_place_badge(bbox: tuple[int, int, int, int], placed: list[tuple[int, int, int, int]]) -> bool:
    return not any(_overlaps(_inflate(bbox, 2), pbox) for pbox in placed)


def _solve_floor_badges(
    ordered: list[Door],
    candidates_map: dict[str, list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]]],
    floor_index: int,
) -> tuple[dict[str, tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]], list[str]]:
    chosen: dict[str, tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]] = {}
    placed_boxes: list[tuple[int, int, int, int]] = []

    def _backtrack(idx: int) -> bool:
        if idx == len(ordered):
            return True
        door = ordered[idx]
        for rid, bbox, tbox in candidates_map[door.id]:
            if not _can_place_badge(bbox, placed_boxes):
                continue
            chosen[door.id] = (rid, bbox, tbox)
            placed_boxes.append(bbox)
            if _backtrack(idx + 1):
                return True
            placed_boxes.pop()
            del chosen[door.id]
        return False

    if _backtrack(0):
        return chosen, []
    chosen.clear()
    placed_boxes.clear()
    probs: list[str] = []
    for door in ordered:
        slot = next(((rid, bbox, tbox) for rid, bbox, tbox in candidates_map[door.id] if _can_place_badge(bbox, placed_boxes)), None)
        if slot is not None:
            chosen[door.id] = slot
            placed_boxes.append(slot[1])
        else:
            probs.append(f"floor {floor_index} door {door.id}: no collision-free badge slot near doorway")
    return chosen, probs


def compute_door_badge_layout(spec: SceneSpec) -> tuple[dict[str, DoorBadgeLayout], list[str]]:
    sym_infos = door_symbol_info(spec)
    all_layouts: dict[str, DoorBadgeLayout] = {}
    problems: list[str] = []

    for floor in spec.floors:
        floor_doors = [d for d in spec.doors if d.floor == floor.index and d.kind == "internal"]
        if not floor_doors:
            continue
        obstacles = _floor_static_obstacles(spec, floor.index, sym_infos)
        candidates_map = {d.id: _candidate_badge_slots(spec, d, sym_infos[d.id], obstacles) for d in floor_doors}
        ordered = sorted(floor_doors, key=lambda d: (len(candidates_map[d.id]), d.id))
        chosen, floor_problems = _solve_floor_badges(ordered, candidates_map, floor.index)
        problems.extend(floor_problems)

        other_anchors = [(d.id, sym_infos[d.id].anchor_px) for d in floor_doors]
        for door in floor_doors:
            if door.id not in chosen:
                continue
            rid, bbox, tbox = chosen[door.id]
            info = sym_infos[door.id]
            bcx, bcy = _box_center(bbox)
            dist = math.hypot(bcx - info.anchor_px[0], bcy - info.anchor_px[1])
            other_dists = [math.hypot(bcx - oa[0], bcy - oa[1]) for odid, oa in other_anchors if odid != door.id]
            p_badge = _nearest_point_on_box(bbox, info.anchor_px)
            p_gap = _nearest_point_on_box(info.gap_box, p_badge)
            all_layouts[door.id] = DoorBadgeLayout(
                door_id=door.id,
                floor=floor.index,
                room_id=rid,
                door_anchor_px=info.anchor_px,
                badge_box=bbox,
                text_box=tbox,
                tick_line=(p_gap[0], p_gap[1], p_badge[0], p_badge[1]),
                distance_px=round(dist, 2),
                nearest_other_door_distance_px=round(min(other_dists), 2) if other_dists else None,
            )

    return all_layouts, problems


def check_label_fit(spec: SceneSpec) -> list[str]:
    problems: list[str] = []
    labels = stair_labels(spec)
    for room in spec.rooms:
        width_px, height_px = room.width * CELL, room.height * CELL
        label_box = _room_label_box_local(room)
        if label_box is None:
            problems.append(f"room {room.label}: no legible font size fits its label")
            continue
        boxes: list[tuple[str, tuple[int, int, int, int]]] = [("room label", label_box), *_room_extras(room, spec, labels, True)]
        for name, box in boxes:
            if box[0] < 1 or box[1] < 1 or box[2] > width_px - 1 or box[3] > height_px - 1:
                problems.append(f"room {room.label}: {name} crosses the room boundary")
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _overlaps(boxes[i][1], boxes[j][1]):
                    problems.append(f"room {room.label}: {boxes[i][0]} overlaps {boxes[j][0]}")

    layouts, badge_problems = compute_door_badge_layout(spec)
    problems.extend(badge_problems)
    for door in spec.doors:
        if door.kind == "internal" and door.id not in layouts and not badge_problems:
            problems.append(f"door {door.id}: missing rendered badge layout")
    return problems


def required_legend_keys(spec: SceneSpec) -> set[str]:
    keys = {"room", "door", "note"}
    if any(d.state == "blocked" for d in spec.doors):
        keys.add("blocked")
    if any(d.is_one_way for d in spec.doors):
        keys.add("one_way")
    if spec.exit_doors:
        keys.add("exit")
    if any(d.kind == "stair" for d in spec.doors):
        keys.add("stair")
    if spec.distractors:
        keys.add("distractor")
    return keys


def legend_entries(spec: SceneSpec) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = [("room", "letter = room"), ("door", "door (D# = door ID)")]
    if any(d.state == "blocked" for d in spec.doors):
        entries.append(("blocked", "blocked door (impassable)"))
    if any(d.is_one_way for d in spec.doors):
        entries.append(("one_way", "one-way door (arrow = allowed direction)"))
    if spec.exit_doors:
        entries.append(("exit", "E# = emergency exit"))
    if any(d.kind == "stair" for d in spec.doors):
        entries.append(("stair", "S# = staircase (same S# links floors)"))
    if spec.distractors:
        entries.append(("distractor", "OBJ-# = object (ignore)"))
    entries.append(("note", "each door or staircase counts as 1 connection"))
    return entries


def _draw_centered(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int, fill: Any) -> None:
    left, top, right, bottom = _font(size).getbbox(text)
    draw.text((x - (right - left) / 2 - left, y - (bottom - top) / 2 - top), text, font=_font(size), fill=fill)


def _draw_top_left(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, size: int, fill: Any) -> None:
    left, top, _r, _b = _font(size).getbbox(text)
    draw.text((x - left, y - top), text, font=_font(size), fill=fill)


def _arrow(draw: ImageDraw.ImageDraw, cx: float, cy: float, dx: float, dy: float, color: Any, length: float = 12.0, width: float = 11.0) -> None:
    perp_x, perp_y = -dy, dx
    tip = (cx + dx * (length / 2), cy + dy * (length / 2))
    bx, by = cx - dx * (length / 2), cy - dy * (length / 2)
    draw.polygon([tip, (bx + perp_x * (width / 2), by + perp_y * (width / 2)), (bx - perp_x * (width / 2), by - perp_y * (width / 2))], fill=color)


def _draw_door(draw: ImageDraw.ImageDraw, door: Door, info: DoorSymbolInfo, badge: DoorBadgeLayout | None, ox: int, oy: int) -> None:
    c_gap = _shift_box(info.gap_box, ox, oy)
    x, y = info.anchor_px[0] + ox, info.anchor_px[1] + oy
    if door.kind == "exit":
        draw.rectangle((c_gap[0] + 1, c_gap[1] + 1, c_gap[2] - 1, c_gap[3] - 1), fill=WHITE)
        draw.line((x, c_gap[1], x, c_gap[3]) if info.vertical else (c_gap[0], y, c_gap[2], y), fill=EXIT_COLOR, width=5)
        assert info.exit_label_box is not None
        ecx, ecy = _box_center(info.exit_label_box)
        _draw_centered(draw, ecx + ox, ecy + oy, door.exit_label or "", EXIT_LABEL_SIZE, EXIT_COLOR)
        return

    if door.state == "blocked":
        draw.rectangle(c_gap, fill=BLOCKED_BG, outline=BLOCKED, width=2)
        draw.line((c_gap[0] + 2, c_gap[1] + 2, c_gap[2] - 2, c_gap[3] - 2), fill=BLOCKED, width=3)
        draw.line((c_gap[0] + 2, c_gap[3] - 2, c_gap[2] - 2, c_gap[1] + 2), fill=BLOCKED, width=3)
    else:
        draw.rectangle(c_gap, fill=WHITE)
        if info.vertical:
            draw.line((c_gap[0], c_gap[1], c_gap[2], c_gap[1]), fill=DOOR_COLOR, width=2)
            draw.line((c_gap[0], c_gap[3], c_gap[2], c_gap[3]), fill=DOOR_COLOR, width=2)
        else:
            draw.line((c_gap[0], c_gap[1], c_gap[0], c_gap[3]), fill=DOOR_COLOR, width=2)
            draw.line((c_gap[2], c_gap[1], c_gap[2], c_gap[3]), fill=DOOR_COLOR, width=2)
        draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill=DOOR_COLOR)
        if door.is_one_way and info.direction_vec is not None:
            dx, dy = info.direction_vec
            draw.line((x - dx * 2, y - dy * 2, x + dx * 16, y + dy * 16), fill=ONE_WAY, width=3)
            _arrow(draw, x + dx * 19, y + dy * 19, dx, dy, ONE_WAY, length=12.0, width=11.0)

    if badge is not None:
        tx0, ty0, tx1, ty1 = badge.tick_line
        draw.line((tx0 + ox, ty0 + oy, tx1 + ox, ty1 + oy), fill=DOOR_TICK_COLOR, width=1)
        draw.rounded_rectangle(_shift_box(badge.badge_box, ox, oy), radius=3, fill=DOOR_BADGE_BG, outline=DOOR_BADGE_BORDER, width=1)
        _draw_top_left(draw, badge.text_box[0] + ox, badge.text_box[1] + oy, badge.door_id, DOOR_LABEL_SIZE, DOOR_BADGE_TEXT)


def _draw_stair(draw: ImageDraw.ImageDraw, room: Room, anchor: tuple[float, float], label: str, ox: int, oy: int) -> None:
    box = _shift_box(stair_boxes(room, anchor), int(ox + room.x0 * CELL), int(oy + room.y0 * CELL))
    draw.rectangle(box, fill=(247, 245, 252), outline=STAIR_COLOR, width=2)
    for index in range(1, 4):
        step = box[1] + index * (box[3] - box[1]) / 4
        draw.line((box[0] + 1, step, box[2] - 1, step), fill=(206, 198, 226), width=1)
    _draw_centered(draw, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, label, STAIR_LABEL_SIZE, STAIR_COLOR)


def _draw_distractor(image: Image.Image, draw: ImageDraw.ImageDraw, room: Room, distractor: Distractor, ox: int, oy: int) -> None:
    icon, text_box = distractor_boxes(room, distractor)
    sx, sy = int(ox + room.x0 * CELL), int(oy + room.y0 * CELL)
    draw.ellipse(_shift_box(icon, sx, sy), outline=OBJECT_COLOR, width=1)
    if distractor.label_rotation % 360 == 0:
        _draw_top_left(draw, text_box[0] + sx, text_box[1] + sy, distractor.label, OBJECT_LABEL_SIZE, OBJECT_COLOR)
        return
    width, height = text_size(distractor.label, OBJECT_LABEL_SIZE)
    patch = Image.new("RGBA", (width + 4, height + 4), (0, 0, 0, 0))
    left, top, _r, _b = _font(OBJECT_LABEL_SIZE).getbbox(distractor.label)
    ImageDraw.Draw(patch).text((2 - left, 2 - top), distractor.label, font=_font(OBJECT_LABEL_SIZE), fill=OBJECT_COLOR)
    patch = patch.rotate(distractor.label_rotation, expand=True)
    image.paste(patch, (text_box[0] + sx - 2, text_box[1] + sy - 2), patch)


def _draw_symbol(draw: ImageDraw.ImageDraw, kind: str, x: int, y: int, size: int = 20) -> None:
    mid = size / 2
    if kind == "room":
        draw.text((x + 4, y + 2), "A", font=_font(15), fill=LABEL_FILL)
    elif kind == "door":
        draw.rounded_rectangle((x + 1, y + 2, x + size + 3, y + size - 3), radius=3, fill=DOOR_BADGE_BG, outline=DOOR_BADGE_BORDER, width=1)
        _draw_centered(draw, x + (size + 4) / 2, y + size / 2 - 1, "D1", 10, DOOR_BADGE_TEXT)
    elif kind == "blocked":
        draw.rectangle((x + 2, y + 2, x + size - 2, y + size - 2), fill=BLOCKED_BG, outline=BLOCKED, width=2)
        draw.line((x + 4, y + 4, x + size - 4, y + size - 4), fill=BLOCKED, width=2)
        draw.line((x + 4, y + size - 4, x + size - 4, y + 4), fill=BLOCKED, width=2)
    elif kind == "one_way":
        draw.line((x + 1, y + mid, x + size - 6, y + mid), fill=ONE_WAY, width=3)
        _arrow(draw, x + size - 5, y + mid, 1.0, 0.0, ONE_WAY, length=8, width=8)
    elif kind == "exit":
        draw.line((x + 2, y + 1, x + 2, y + size - 1), fill=EXIT_COLOR, width=4)
        draw.text((x + 6, y + 3), "E1", font=_font(10), fill=EXIT_COLOR)
    elif kind == "stair":
        draw.rectangle((x + 2, y + 2, x + size - 2, y + size - 2), outline=STAIR_COLOR, width=2)
        for index in range(1, 4):
            step = y + 2 + index * (size - 4) / 4
            draw.line((x + 3, step, x + size - 3, step), fill=STAIR_COLOR, width=1)
    elif kind == "distractor":
        draw.ellipse((x + mid - 4, y + mid - 4, x + mid + 4, y + mid + 4), outline=OBJECT_COLOR, width=1)
    else:
        draw.text((x + 6, y + 3), "i", font=_font(13), fill=(90, 94, 100))


def _render_plan(spec: SceneSpec) -> Image.Image:
    floors = spec.floors
    width = PAD * 2 + max(floor.grid_width for floor in floors) * CELL
    blocks = [FLOOR_TITLE_H + floor.grid_height * CELL for floor in floors]
    height = PAD + sum(blocks) + FLOOR_GAP * (len(floors) - 1) + PAD
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    labels, sym_infos = stair_labels(spec), door_symbol_info(spec)
    badges, _problems = compute_door_badge_layout(spec)
    offsets = floor_offsets(spec)

    y = PAD
    for floor, block in zip(floors, blocks):
        ox, oy = offsets[floor.index]
        draw.text((PAD, y + 5), floor.label, font=_font(14), fill=(70, 74, 82))
        rooms = [r for r in spec.rooms if r.floor == floor.index]
        for index, room in enumerate(rooms):
            draw.rectangle((ox + room.x0 * CELL, oy + room.y0 * CELL, ox + room.x1 * CELL, oy + room.y1 * CELL), fill=ROOM_FILLS[index % len(ROOM_FILLS)], outline=WALL, width=2)
        for room in rooms:
            style = room_label_style(room)
            if style is not None:
                size, cx, cy, _w, _h = style
                _draw_centered(draw, ox + room.x0 * CELL + cx, oy + room.y0 * CELL + cy, room.label, size, LABEL_FILL)
        floor_room_ids = {room.id for room in rooms}
        for door in spec.doors:
            if door.kind != "stair":
                continue
            if door.a_room in floor_room_ids:
                _draw_stair(draw, spec.room(door.a_room), door.anchor, labels[door.id], ox, oy)
            elif door.b_room in floor_room_ids and door.b_anchor is not None:
                _draw_stair(draw, spec.room(door.b_room), door.b_anchor, labels[door.id], ox, oy)
        for distractor in spec.distractors:
            droom = spec.room(distractor.room_id)
            if droom.floor == floor.index:
                _draw_distractor(image, draw, droom, distractor, ox, oy)
        for door in spec.doors:
            if door.floor == floor.index and door.kind != "stair":
                _draw_door(draw, door, sym_infos[door.id], badges.get(door.id), ox, oy)
        y += block + FLOOR_GAP
    return image


def _legend_rows(spec: SceneSpec, width: int) -> list[list[tuple[str, str]]]:
    available, icon_width, gap = width - 2 * LEGEND_PAD, 25, 18
    rows: list[list[tuple[str, str]]] = [[]]
    row_width = 0
    for kind, text in legend_entries(spec):
        entry_width = icon_width + 5 + text_size(text, LEGEND_TEXT_SIZE)[0] + gap
        if rows[-1] and row_width + entry_width > available:
            rows.append([])
            row_width = 0
        rows[-1].append((kind, text))
        row_width += entry_width
    return rows


def _render_legend(spec: SceneSpec, width: int) -> Image.Image:
    rows, icon_width, gap = _legend_rows(spec, width), 25, 18
    image = Image.new("RGB", (width, LEGEND_PAD * 2 + len(rows) * LEGEND_ROW_H), LEGEND_BG)
    draw = ImageDraw.Draw(image)
    draw.line((0, 0, width, 0), fill=(202, 206, 212))
    y = LEGEND_PAD
    for row in rows:
        x = LEGEND_PAD
        for kind, text in row:
            _draw_symbol(draw, kind, x, y)
            tw, th = text_size(text, LEGEND_TEXT_SIZE)
            draw.text((x + icon_width + 4, y + (20 - th) // 2), text, font=_font(LEGEND_TEXT_SIZE), fill=LEGEND_TEXT)
            x += icon_width + 5 + tw + gap
        y += LEGEND_ROW_H
    return image


def render_scene(spec: SceneSpec) -> Image.Image:
    plan = _render_plan(spec)
    rotation = int(spec.knobs.get("rotation", 0) or 0) % 360
    if rotation:
        plan = plan.rotate(rotation, expand=True, fillcolor=WHITE)
    contrast = float(spec.knobs.get("contrast", 1.0) or 1.0)
    if abs(contrast - 1.0) > 1e-3:
        plan = ImageEnhance.Contrast(plan).enhance(contrast)
    legend = _render_legend(spec, plan.width)
    canvas = Image.new("RGB", (max(plan.width, legend.width), plan.height + legend.height), WHITE)
    canvas.paste(plan, (0, 0))
    canvas.paste(legend, (0, plan.height))
    return canvas


def render_png_bytes(spec: SceneSpec) -> bytes:
    buffer = io.BytesIO()
    render_scene(spec).save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def _render_glyph_mask(text: str, size: int) -> tuple[list[float], int, int]:
    w, h = text_size(text, size)
    mask_img = Image.new("L", (max(1, w), max(1, h)), 255)
    left, top, _r, _b = _font(size).getbbox(text)
    ImageDraw.Draw(mask_img).text((-left, -top), text, font=_font(size), fill=0)
    return [(255.0 - float(v)) / 255.0 for v in mask_img.getdata()], max(1, w), max(1, h)


def _normalized_glyph_iou(image: Image.Image, box: tuple[int, int, int, int], text: str, size: int) -> float:
    tmpl, tw, th = _render_glyph_mask(text, size)
    tmpl_bin = [v > 0.25 for v in tmpl]
    if not any(tmpl_bin):
        return 0.0
    best_iou, (iw, ih) = 0.0, image.size
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx0, cy0 = box[0] + dx, box[1] + dy
            cx1, cy1 = cx0 + tw, cy0 + th
            if cx0 < 0 or cy0 < 0 or cx1 > iw or cy1 > ih:
                continue
            pix = [float(p) for p in image.crop((cx0, cy0, cx1, cy1)).convert("L").getdata()]
            hi, lo = max(pix), min(pix)
            if hi - lo < 30.0:
                continue
            thresh = lo + 0.52 * (hi - lo)
            obs_bin = [p <= thresh for p in pix]
            inter = sum(1 for a, b in zip(tmpl_bin, obs_bin) if a and b)
            union = sum(1 for a, b in zip(tmpl_bin, obs_bin) if a or b)
            if union > 0:
                best_iou = max(best_iou, inter / union)
    return round(best_iou, 4)


def verify_rendered_evidence(spec: SceneSpec, image: Image.Image, *, task_type: str = "", query: dict[str, Any] | None = None) -> dict[str, Any]:
    query = query or {}
    issues = [f"layout_overlap:{err}" for err in check_label_fit(spec)]
    warnings: list[str] = []
    review_reasons: list[str] = []
    internal_doors = [d for d in spec.doors if d.kind == "internal"]

    def _early(passed: bool, reliable: bool, review: bool) -> dict[str, Any]:
        return {
            "passed": passed,
            "pixel_proof_reliable": reliable,
            "requires_human_review": review,
            "issues": issues,
            "warnings": warnings,
            "review_reasons": review_reasons,
            "door_badges_verified": 0,
            "door_badges_expected": len(internal_doors),
            "min_badge_glyph_iou": None,
        }

    rotation = int(spec.knobs.get("rotation", 0) or 0) % 360
    if rotation != 0:
        review_reasons.append(f"rotated_canvas_unverified_pixels:{rotation}")
        return _early(not issues, False, True)

    exp_w, exp_h = expected_canvas_size(spec)
    if image.size != (exp_w, exp_h):
        issues.append(f"canvas_size_mismatch:got={list(image.size)}:expected={[exp_w, exp_h]}")
        return _early(False, False, False)

    def _crop_pixels(box: tuple[int, int, int, int], ox: int, oy: int):
        return image.crop(_shift_box(box, ox, oy)).getdata()

    offsets, sym_infos = floor_offsets(spec), door_symbol_info(spec)
    badges, _bp = compute_door_badge_layout(spec)
    verified_badges = 0
    min_badge_iou: float | None = None
    queried_door_id = str(query["door_id"]) if "door_id" in query else None

    for door in internal_doors:
        ox, oy = offsets[door.floor]
        info, badge = sym_infos[door.id], badges.get(door.id)
        if badge is None:
            issues.append(f"missing_door_badge_layout:{door.id}")
            continue
        if badge.distance_px > MAX_BADGE_DIST_PX:
            issues.append(f"door_badge_too_far:{door.id}:{badge.distance_px}px")
        elif badge.distance_px > HIGH_CONF_BADGE_DIST_PX:
            review_reasons.append(f"door_badge_offset:{door.id}:{badge.distance_px}px")
        if badge.room_id not in (door.a_room, door.b_room):
            issues.append(f"door_badge_wrong_room:{door.id}:{badge.room_id}")

        blumas = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in _crop_pixels(badge.badge_box, ox, oy)]
        dark_px, bright_px = sum(1 for l in blumas if l < 135.0), sum(1 for l in blumas if l > 215.0)
        if dark_px < 12 or bright_px < 20:
            issues.append(f"missing_door_badge_pixels:{door.id}:dark={dark_px}:bright={bright_px}")
            continue

        tbox = _shift_box(badge.text_box, ox, oy)
        iou = _normalized_glyph_iou(image, tbox, door.id, DOOR_LABEL_SIZE)
        confusable_ids = [f"D{door.id[1:-1]}{alt}" for alt in ("0", "3", "5", "6", "8", "9") if door.id.startswith("D") and door.id[1:].isdigit() and door.id[-1] != alt]
        best_alt_iou = max((_normalized_glyph_iou(image, tbox, cid, DOOR_LABEL_SIZE) for cid in confusable_ids), default=0.0)
        min_badge_iou = iou if min_badge_iou is None else min(min_badge_iou, iou)
        if iou < 0.45 or (confusable_ids and iou <= best_alt_iou):
            issues.append(f"door_badge_glyph_mismatch:{door.id}:iou={iou}:best_alt={best_alt_iou}")
        else:
            verified_badges += 1
            if iou < 0.68:
                review_reasons.append(f"low_glyph_confidence:{door.id}:iou={iou}")

        if door.state == "blocked":
            red_px = sum(1 for r, g, b in _crop_pixels(info.gap_box, ox, oy) if (r - g) >= 45 and (r - b) >= 45)
            if red_px < 18:
                issues.append(f"missing_blocked_indicator_pixels:{door.id}:red={red_px}")

        if door.is_one_way and info.arrow_probe_dst is not None and info.arrow_probe_opp is not None:
            dst_blue = sum(1 for r, g, b in _crop_pixels(info.arrow_probe_dst, ox, oy) if (b - r) >= 40 and (b - g) >= 15)
            opp_blue = sum(1 for r, g, b in _crop_pixels(info.arrow_probe_opp, ox, oy) if (b - r) >= 40 and (b - g) >= 15)
            if dst_blue < 18 or dst_blue <= opp_blue * 2 + 4:
                issues.append(f"missing_or_misdirected_one_way_arrow:{door.id}:dst_blue={dst_blue}:opp_blue={opp_blue}")

    if queried_door_id is not None and queried_door_id not in badges:
        issues.append(f"queried_door_badge_missing:{queried_door_id}")

    for door in spec.exit_doors:
        ox, oy = offsets[door.floor]
        info = sym_infos[door.id]
        green_bar = sum(1 for r, g, b in _crop_pixels(info.gap_box, ox, oy) if (g - r) >= 30 and g >= 80)
        if green_bar < 15:
            issues.append(f"missing_exit_bar_pixels:{door.exit_label}:green={green_bar}")
        if info.exit_label_box is not None and door.exit_label:
            green_txt = sum(1 for r, g, b in _crop_pixels(info.exit_label_box, ox, oy) if (g - r) >= 25 and g >= 70)
            if green_txt < 8:
                issues.append(f"missing_exit_label_pixels:{door.exit_label}:green={green_txt}")

    s_labels = stair_labels(spec)
    for door in spec.doors:
        if door.kind != "stair":
            continue
        assert door.b_room is not None and door.b_anchor is not None
        for rid, anch in ((door.a_room, door.anchor), (door.b_room, door.b_anchor)):
            room = spec.room(rid)
            ox, oy = offsets[room.floor]
            scrop = _crop_pixels(stair_boxes(room, anch), ox + round(room.x0 * CELL), oy + round(room.y0 * CELL))
            purple_px = sum(1 for r, g, b in scrop if (b - g) >= 12 and (r + b) > 2 * g + 16)
            if purple_px < 18:
                issues.append(f"missing_stair_pixels:{s_labels[door.id]}@{room.label}:purple={purple_px}")

    for room in spec.rooms:
        ox, oy = offsets[room.floor]
        rbox = _room_label_box_floor(room)
        if rbox is None:
            issues.append(f"missing_room_label_box:{room.label}")
            continue
        dark_px = sum(1 for r, g, b in _crop_pixels(rbox, ox, oy) if (0.299 * r + 0.587 * g + 0.114 * b) < 140.0)
        if dark_px < 8:
            issues.append(f"missing_room_label_pixels:{room.label}:dark={dark_px}")

    if task_type == "blocked_door" and queried_door_id is not None and (queried_door_id not in badges or verified_badges < len(internal_doors)):
        warnings.append(f"incomplete_door_badge_verification_for:{queried_door_id}")
    if task_type == "one_way_doors" and not any(d.is_one_way for d in spec.doors):
        issues.append("missing_one_way_door_in_spec")

    return {
        "passed": not issues,
        "pixel_proof_reliable": not issues and not review_reasons,
        "requires_human_review": bool(review_reasons),
        "issues": issues,
        "warnings": warnings,
        "review_reasons": review_reasons,
        "door_badges_verified": verified_badges,
        "door_badges_expected": len(internal_doors),
        "min_badge_glyph_iou": min_badge_iou,
    }
