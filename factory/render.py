"""Deterministic PNG rendering of a scene specification.

The renderer draws *only* what the specification contains: rooms, doors (with
their state and direction), exits, staircases, labelled objects and a legend.
It never invents a connection, so image and specification stay consistent.

Layout constants and the geometry helpers in this module are also used by
gate 4 (readability) so that "the label fits" is measured, not guessed.
"""

from __future__ import annotations

import io
from functools import lru_cache

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .spec import Door, Distractor, FloorPlan, Room, SceneSpec

CELL = 26
PAD = 42
FLOOR_TITLE_H = 28
FLOOR_GAP = 26
LEGEND_PAD = 14
LEGEND_ROW_H = 24

WHITE = (255, 255, 255)
WALL = (38, 43, 51)
ROOM_FILLS = ((247, 249, 252), (238, 243, 249))
LABEL_FILL = (32, 36, 42)
DOOR_COLOR = (110, 116, 128)
BLOCKED = (198, 40, 40)
ONE_WAY = (24, 88, 190)
EXIT_COLOR = (0, 125, 70)
STAIR_COLOR = (96, 70, 160)
OBJECT_COLOR = (118, 94, 58)
LEGEND_BG = (252, 252, 253)
LEGEND_TEXT = (50, 54, 60)

OBJECT_RADIUS = 5
OBJECT_LABEL_SIZE = 9
EXIT_LABEL_SIZE = 12
LEGEND_TEXT_SIZE = 11


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=max(6, int(size)))


def text_size(text: str, size: int) -> tuple[int, int]:
    left, top, right, bottom = _font(size).getbbox(text)
    return right - left, bottom - top


def fit_font_size(
    text: str, max_width: int, max_height: int, max_size: int = 30, min_size: int = 9
) -> int | None:
    """Largest font size at which ``text`` fits the box, or ``None``."""

    for size in range(max_size, min_size - 1, -1):
        width, height = text_size(text, size)
        if width <= max_width and height <= max_height:
            return size
    return None


def room_label_style(room: Room) -> tuple[int, int, int, int, int] | None:
    """``(font_size, centre_x, centre_y, width, height)`` in floor-local pixels."""

    width_px = room.width * CELL
    height_px = room.height * CELL
    size = fit_font_size(room.label, int(width_px) - 14, int(height_px) - 14, max_size=26)
    if size is None:
        return None
    width, height = text_size(room.label, size)
    return size, int(width_px // 2), int(height_px // 2), width, height


def _room_label_box(room: Room) -> tuple[int, int, int, int] | None:
    style = room_label_style(room)
    if style is None:
        return None
    _size, cx, cy, width, height = style
    return (cx - width // 2 - 1, cy - height // 2 - 1, cx + width // 2 + 1, cy + height // 2 + 1)


def distractor_boxes(
    room: Room, distractor: Distractor
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Icon box and label box, in room-local pixels."""

    x = (distractor.anchor[0] - room.x0) * CELL
    y = (distractor.anchor[1] - room.y0) * CELL
    icon = (
        int(x - OBJECT_RADIUS),
        int(y - OBJECT_RADIUS),
        int(x + OBJECT_RADIUS),
        int(y + OBJECT_RADIUS),
    )
    width, height = text_size(distractor.label, OBJECT_LABEL_SIZE)
    if distractor.label_rotation % 180 == 90:
        width, height = height, width
    left = int(x + OBJECT_RADIUS + 3)
    top = int(y - height / 2)
    return icon, (left, top, left + width, top + height)


def stair_labels(spec: SceneSpec) -> dict[str, str]:
    """``door id -> short staircase label`` (``S1``, ``S2``, ...).

    The label is drawn on both floors a staircase touches, so the two halves can
    be paired without a connector line. ``S#`` is reserved for staircases: room
    labels are letters only and objects carry a letter-plus-digit tag.
    """

    stairs = [door for door in spec.doors if door.kind == "stair"]
    return {door.id: f"S{index}" for index, door in enumerate(stairs, start=1)}


def stair_boxes(room: Room, anchor: tuple[float, float]) -> tuple[int, int, int, int]:
    """Staircase footprint box, in room-local pixels.

    The label is drawn inside the footprint, so one box is enough for gate 4.
    """

    half = 0.5 * CELL
    x = (anchor[0] - room.x0) * CELL
    y = (anchor[1] - room.y0) * CELL
    return (int(x - half), int(y - half), int(x + half), int(y + half))


def _union(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _overlaps(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return min(first[2], second[2]) - max(first[0], second[0]) > 1 and min(
        first[3], second[3]
    ) - max(first[1], second[1]) > 1


# --------------------------------------------------------------------------
# Readability checks (gate 4)
# --------------------------------------------------------------------------
def check_label_fit(spec: SceneSpec) -> list[str]:
    """Problems that would make the plan unreadable at the rendered resolution."""

    problems: list[str] = []
    labels = stair_labels(spec)
    for room in spec.rooms:
        width_px = room.width * CELL
        height_px = room.height * CELL
        label_box = _room_label_box(room)
        if label_box is None:
            problems.append(f"room {room.label}: no legible font size fits its label")
            continue

        boxes: list[tuple[str, tuple[int, int, int, int]]] = [("room label", label_box)]

        for distractor in spec.distractors:
            if distractor.room_id != room.id:
                continue
            icon, text = distractor_boxes(room, distractor)
            boxes.append((f"object '{distractor.label}'", _union(icon, text)))

        for door in spec.doors:
            if door.kind != "stair":
                continue
            label = labels[door.id]
            if door.a_room == room.id:
                anchor = door.anchor
            elif door.b_room == room.id:
                anchor = door.b_anchor
            else:
                anchor = None
            if anchor is not None:
                boxes.append((f"staircase {label}", stair_boxes(room, anchor)))

        for name, box in boxes:
            if box[0] < 1 or box[1] < 1 or box[2] > width_px - 1 or box[3] > height_px - 1:
                problems.append(f"room {room.label}: {name} crosses the room boundary")

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _overlaps(boxes[i][1], boxes[j][1]):
                    problems.append(
                        f"room {room.label}: {boxes[i][0]} overlaps {boxes[j][0]}"
                    )
    return problems


# --------------------------------------------------------------------------
# Legend
# --------------------------------------------------------------------------
def required_legend_keys(spec: SceneSpec) -> set[str]:
    """Symbols the legend must explain for this scene."""

    keys = {"room", "door", "note"}
    if any(door.state == "blocked" for door in spec.doors):
        keys.add("blocked")
    if any(door.is_one_way for door in spec.doors):
        keys.add("one_way")
    if spec.exit_doors:
        keys.add("exit")
    if any(door.kind == "stair" for door in spec.doors):
        keys.add("stair")
    if spec.distractors:
        keys.add("distractor")
    return keys


def legend_entries(spec: SceneSpec) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = [
        ("room", "letter = room label"),
        ("door", "door between rooms"),
    ]
    if any(door.state == "blocked" for door in spec.doors):
        entries.append(("blocked", "blocked door (impassable)"))
    if any(door.is_one_way for door in spec.doors):
        entries.append(("one_way", "one-way door (arrow = allowed direction)"))
    if spec.exit_doors:
        entries.append(("exit", "labelled E# = emergency exit"))
    if any(door.kind == "stair" for door in spec.doors):
        entries.append(("stair", "staircase; same S# = same staircase on another floor"))
    if spec.distractors:
        entries.append(("distractor", "labelled object, not a room"))
    entries.append(("note", "a door and a staircase each count as one connection"))
    return entries


# --------------------------------------------------------------------------
# Drawing primitives
# --------------------------------------------------------------------------
def _draw_centered(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int, fill) -> None:
    left, top, right, bottom = _font(size).getbbox(text)
    draw.text((x - (right - left) / 2 - left, y - (bottom - top) / 2 - top), text, font=_font(size), fill=fill)


def _arrow(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
    color,
    length: float = 13.0,
    width: float = 7.0,
) -> None:
    perp_x, perp_y = -dy, dx
    tip = (cx + dx * length / 2, cy + dy * length / 2)
    base_x = cx - dx * length / 2
    base_y = cy - dy * length / 2
    draw.polygon(
        [
            tip,
            (base_x + perp_x * width / 2, base_y + perp_y * width / 2),
            (base_x - perp_x * width / 2, base_y - perp_y * width / 2),
        ],
        fill=color,
    )


def _draw_door(draw: ImageDraw.ImageDraw, spec: SceneSpec, door: Door, ox: int, oy: int) -> None:
    ax, ay = door.anchor
    x = ox + ax * CELL
    y = oy + ay * CELL
    vertical = abs(ax - round(ax)) < 1e-6

    if vertical:
        gap = (x - 5, y - 9, x + 5, y + 9)
    else:
        gap = (x - 9, y - 5, x + 9, y + 5)

    draw.rectangle(gap, fill=WHITE)
    if door.kind == "exit":
        if vertical:
            draw.line((x, y - 9, x, y + 9), fill=EXIT_COLOR, width=4)
        else:
            draw.line((x - 9, y, x + 9, y), fill=EXIT_COLOR, width=4)
        _draw_exit_label(draw, spec, door, ox, oy)
        return

    if door.state == "blocked":
        draw.rectangle(gap, outline=BLOCKED, width=1)
        draw.line((gap[0] + 1, gap[1] + 1, gap[2] - 1, gap[3] - 1), fill=BLOCKED, width=3)
        draw.line((gap[0] + 1, gap[3] - 1, gap[2] - 1, gap[1] + 1), fill=BLOCKED, width=3)
        return

    if vertical:
        draw.rectangle((x - 1, y - 9, x + 1, y - 6), fill=DOOR_COLOR)
        draw.rectangle((x - 1, y + 6, x + 1, y + 9), fill=DOOR_COLOR)
    else:
        draw.rectangle((x - 9, y - 1, x - 6, y + 1), fill=DOOR_COLOR)
        draw.rectangle((x + 6, y - 1, x + 9, y + 1), fill=DOOR_COLOR)
    draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill=DOOR_COLOR)

    if door.is_one_way:
        assert door.b_room is not None
        first = spec.room(door.a_room)
        second = spec.room(door.b_room)
        dx = second.centroid[0] - first.centroid[0]
        dy = second.centroid[1] - first.centroid[1]
        if door.direction == "b_to_a":
            dx, dy = -dx, -dy
        if abs(dx) >= abs(dy):
            dx, dy = (1.0 if dx > 0 else -1.0), 0.0
        else:
            dx, dy = 0.0, (1.0 if dy > 0 else -1.0)
        _arrow(draw, x + dx * 11, y + dy * 11, dx, dy, ONE_WAY)


def _draw_exit_label(draw: ImageDraw.ImageDraw, spec: SceneSpec, door: Door, ox: int, oy: int) -> None:
    room = spec.room(door.a_room)
    floor = spec.floors_map[room.floor]
    ax, ay = door.anchor
    # Exits are never placed on the top wall, so the label always has margin.
    if abs(ax) < 1e-6:
        x, y = ox + ax * CELL - 14, oy + ay * CELL
    elif abs(ax - floor.grid_width) < 1e-6:
        x, y = ox + ax * CELL + 14, oy + ay * CELL
    else:
        x, y = ox + ax * CELL, oy + ay * CELL + 14
    label = door.exit_label or ""
    width, height = text_size(label, EXIT_LABEL_SIZE)
    draw.text((x - width / 2, y - height / 2), label, font=_font(EXIT_LABEL_SIZE), fill=EXIT_COLOR)


def _draw_stair(
    draw: ImageDraw.ImageDraw,
    room: Room,
    anchor: tuple[float, float],
    label: str,
    ox: int,
    oy: int,
) -> None:
    icon = stair_boxes(room, anchor)
    shift_x = int(ox + room.x0 * CELL)
    shift_y = int(oy + room.y0 * CELL)
    box = (icon[0] + shift_x, icon[1] + shift_y, icon[2] + shift_x, icon[3] + shift_y)
    draw.rectangle(box, fill=(247, 245, 252), outline=STAIR_COLOR, width=1)
    for index in range(1, 4):
        step = box[1] + index * (box[3] - box[1]) / 4
        draw.line((box[0] + 1, step, box[2] - 1, step), fill=(206, 198, 226), width=1)
    _draw_centered(
        draw,
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2,
        label,
        OBJECT_LABEL_SIZE + 1,
        STAIR_COLOR,
    )


def _draw_distractor(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    room: Room,
    distractor: Distractor,
    ox: int,
    oy: int,
) -> None:
    icon, text_box = distractor_boxes(room, distractor)
    shift_x = int(ox + room.x0 * CELL)
    shift_y = int(oy + room.y0 * CELL)
    draw.ellipse(
        (icon[0] + shift_x, icon[1] + shift_y, icon[2] + shift_x, icon[3] + shift_y),
        outline=OBJECT_COLOR,
        width=1,
    )
    if distractor.label_rotation % 360 == 0:
        draw.text(
            (text_box[0] + shift_x, text_box[1] + shift_y),
            distractor.label,
            font=_font(OBJECT_LABEL_SIZE),
            fill=OBJECT_COLOR,
        )
        return

    width, height = text_size(distractor.label, OBJECT_LABEL_SIZE)
    patch = Image.new("RGBA", (width + 4, height + 4), (0, 0, 0, 0))
    left, top, _right, _bottom = _font(OBJECT_LABEL_SIZE).getbbox(distractor.label)
    ImageDraw.Draw(patch).text(
        (2 - left, 2 - top), distractor.label, font=_font(OBJECT_LABEL_SIZE), fill=OBJECT_COLOR
    )
    patch = patch.rotate(distractor.label_rotation, expand=True)
    image.paste(patch, (text_box[0] + shift_x - 2, text_box[1] + shift_y - 2), patch)


def _draw_symbol(draw: ImageDraw.ImageDraw, kind: str, x: int, y: int, size: int = 18) -> None:
    mid = size / 2
    if kind == "room":
        draw.text((x + 2, y + 1), "A", font=_font(15), fill=LABEL_FILL)
    elif kind == "door":
        draw.line((x, y + mid, x + size, y + mid), fill=WALL, width=2)
        draw.rectangle(
            (x + mid - 3, y + mid - 6, x + mid + 3, y + mid + 6),
            fill=WHITE,
            outline=DOOR_COLOR,
            width=1,
        )
    elif kind == "blocked":
        draw.line((x + 2, y + mid, x + size - 2, y + mid), fill=WALL, width=2)
        draw.line((x + 3, y + 3, x + size - 3, y + size - 3), fill=BLOCKED, width=2)
        draw.line((x + 3, y + size - 3, x + size - 3, y + 3), fill=BLOCKED, width=2)
    elif kind == "one_way":
        draw.line((x + 1, y + mid, x + size - 4, y + mid), fill=ONE_WAY, width=2)
        _arrow(draw, x + size - 5, y + mid, 1.0, 0.0, ONE_WAY, length=7, width=6)
    elif kind == "exit":
        draw.line((x + 2, y + 1, x + 2, y + size - 1), fill=EXIT_COLOR, width=4)
        draw.text((x + 6, y + 2), "E1", font=_font(10), fill=EXIT_COLOR)
    elif kind == "stair":
        draw.rectangle((x + 2, y + 2, x + size - 2, y + size - 2), outline=STAIR_COLOR, width=1)
        for index in range(1, 4):
            step = y + 2 + index * (size - 4) / 4
            draw.line((x + 3, step, x + size - 3, step), fill=STAIR_COLOR, width=1)
    elif kind == "distractor":
        draw.ellipse((x + mid - 4, y + mid - 4, x + mid + 4, y + mid + 4), outline=OBJECT_COLOR, width=1)
    else:
        draw.text((x + 5, y + 2), "i", font=_font(13), fill=(90, 94, 100))


# --------------------------------------------------------------------------
# Scene rendering
# --------------------------------------------------------------------------
def _render_plan(spec: SceneSpec) -> Image.Image:
    floors = spec.floors
    max_width = max(floor.grid_width for floor in floors)
    width = PAD * 2 + max_width * CELL
    blocks = [FLOOR_TITLE_H + floor.grid_height * CELL for floor in floors]
    height = PAD + sum(blocks) + FLOOR_GAP * (len(floors) - 1) + PAD
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)

    labels = stair_labels(spec)
    y = PAD
    for floor, block in zip(floors, blocks):
        ox = PAD + (max_width - floor.grid_width) * CELL // 2
        oy = y + FLOOR_TITLE_H
        draw.text((PAD, y + 5), floor.label, font=_font(14), fill=(70, 74, 82))

        rooms = [room for room in spec.rooms if room.floor == floor.index]
        for index, room in enumerate(rooms):
            box = (
                ox + room.x0 * CELL,
                oy + room.y0 * CELL,
                ox + room.x1 * CELL,
                oy + room.y1 * CELL,
            )
            draw.rectangle(box, fill=ROOM_FILLS[index % len(ROOM_FILLS)], outline=WALL, width=2)

        for room in rooms:
            style = room_label_style(room)
            if style is not None:
                size, cx, cy, _w, _h = style
                _draw_centered(
                    draw,
                    ox + room.x0 * CELL + cx,
                    oy + room.y0 * CELL + cy,
                    room.label,
                    size,
                    LABEL_FILL,
                )

        for door in spec.doors:
            if door.floor == floor.index and door.kind != "stair":
                _draw_door(draw, spec, door, ox, oy)

        floor_room_ids = {room.id for room in rooms}
        for door in spec.doors:
            if door.kind != "stair":
                continue
            label = labels[door.id]
            if door.a_room in floor_room_ids:
                _draw_stair(draw, spec.room(door.a_room), door.anchor, label, ox, oy)
            elif door.b_room in floor_room_ids and door.b_anchor is not None:
                _draw_stair(draw, spec.room(door.b_room), door.b_anchor, label, ox, oy)

        for distractor in spec.distractors:
            distractor_room = spec.room(distractor.room_id)
            if distractor_room.floor == floor.index:
                _draw_distractor(image, draw, distractor_room, distractor, ox, oy)

        y += block + FLOOR_GAP

    return image


def _render_legend(spec: SceneSpec, width: int) -> Image.Image:
    entries = legend_entries(spec)
    icon_width = 22
    gap = 18
    available = width - 2 * LEGEND_PAD

    rows: list[list[tuple[str, str]]] = [[]]
    row_width = 0
    for kind, text in entries:
        entry_width = icon_width + 4 + text_size(text, LEGEND_TEXT_SIZE)[0] + gap
        if rows[-1] and row_width + entry_width > available:
            rows.append([])
            row_width = 0
        rows[-1].append((kind, text))
        row_width += entry_width

    height = LEGEND_PAD * 2 + len(rows) * LEGEND_ROW_H
    image = Image.new("RGB", (width, height), LEGEND_BG)
    draw = ImageDraw.Draw(image)
    draw.line((0, 0, width, 0), fill=(202, 206, 212))

    y = LEGEND_PAD
    for row in rows:
        x = LEGEND_PAD
        for kind, text in row:
            _draw_symbol(draw, kind, x, y)
            _w, text_height = text_size(text, LEGEND_TEXT_SIZE)
            draw.text(
                (x + icon_width + 2, y + (18 - text_height) // 2),
                text,
                font=_font(LEGEND_TEXT_SIZE),
                fill=LEGEND_TEXT,
            )
            x += icon_width + 4 + _w + gap
        y += LEGEND_ROW_H
    return image


def render_scene(spec: SceneSpec) -> Image.Image:
    """Render a specification to an RGB image (deterministic for a given spec)."""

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
    """Render and encode the scene as PNG bytes (no metadata, so deterministic)."""

    buffer = io.BytesIO()
    render_scene(spec).save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()
