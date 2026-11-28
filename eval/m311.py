from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import networkx as nx
import numpy as np
from PIL import Image

from factory.render import stair_labels
from factory.spec import TASK_TYPES, SceneSpec

from .clients import DEFAULT_OLLAMA_BASE_URL, OllamaEvaluator
from .core import (
    encode_png_bytes,
    load_blinded_tasks,
    load_jsonl,
    norm_room_label,
    percentile,
    prf1,
    sha256_bytes,
    wilson_ci,
)

DEFAULT_DATASET_DIR = Path("tasks/pilot_v2")
DEFAULT_M311_DIR = Path("results/m3_11")
QWEN_INSTRUCT_TAG = "qwen3-vl:4b-instruct"

M38B_ROOM_SYS = 'You see ONLY the central interior of one floor-plan room. Ignore any brown OBJ-* labels. Output ONLY valid JSON: {"room_letter": "<single uppercase room letter>"}.'
M38B_STAIR_SYS = 'You see ONE zoomed purple square staircase icon with horizontal step lines and a purple label like S1, S2, S3, or S4. Output ONLY valid JSON: {"stair_id": "S<int>", "state": "open|blocked"}. Rules: ignore horizontal step lines behind the digit; state="blocked" ONLY if a bold RED X is drawn over the icon, otherwise "open".'
M38B_EXIT_SYS = 'You see ONE zoomed green emergency exit bar labeled E1 or E2 on a dark outer wall. Output ONLY valid JSON: {"exit_id": "E<int>", "state": "open|blocked"}. Rules: a normal green exit bar is ALWAYS "open"; set state="blocked" ONLY if a bold RED X is drawn across the green exit bar!'
M311_BADGE_SYS = 'You see ONLY a tightly cropped beige door badge pill labeled D followed by digits (e.g. D1, D3, D12). Output ONLY valid JSON: {"door_id": "D<int>", "uncertain": false}. If the badge digits cannot be read reliably, set "door_id": "unknown" and "uncertain": true.'
M311_BLOCKED_SYS = 'You see ONE zoomed physical doorway opening in a floor plan wall (badge ID removed). Output ONLY valid JSON: {"blocked_state": "open|blocked|uncertain"}. Rules: return "blocked" when a bold RED X or red box crosses the doorway opening. Black wall lines and white doorway gaps with no red X are "open". Return "uncertain" ONLY if red vs open is genuinely ambiguous or occluded.'
M311_ARROW_SYS = 'You see ONLY the centered doorway opening and adjacent room interiors on either side (badge ID pill excluded). Output ONLY valid JSON: {"direction": "<enum>"}. Rules: return a directional arrow enum ONLY when a clearly visible BLUE shaft and triangular BLUE arrowhead pass through the gap into one room. Black wall ticks or dark edge stubs are NOT arrows — if no distinct blue arrow is present, return "none". If ambiguous, return "uncertain" rather than guessing a one-way arrow.'

_DOOR_ID_RE = re.compile(r"^D\d+$")
_EXIT_ID_RE = re.compile(r"^E\d+$")
_STAIR_ID_RE = re.compile(r"^S\d+$")
_OBJ_ID_RE = re.compile(r"^OBJ-\d+$", re.IGNORECASE)
ALLOWED_DOOR_STATES = frozenset({"open", "blocked"})
ALLOWED_DOOR_DIRECTIONS = frozenset({"both", "a_to_b", "b_to_a"})
ALLOWED_STAIR_DIRECTIONS = frozenset({"both", "from_to", "to_from"})
UNCERTAIN_VALUES = frozenset({"unknown", "uncertain", "ambiguous", "unsure", "none_or_uncertain"})
ONEWAY_CLASSES = ("bidirectional", "a_to_b", "b_to_a", "unknown")


@dataclass(frozen=True)
class CanonicalGraph:
    floors: dict[int, str]
    rooms: dict[tuple[int, str], str]
    doors: list[dict[str, Any]]
    exits: list[dict[str, Any]]
    stairs: list[dict[str, Any]]


@dataclass(frozen=True)
class FloorPanelCrop:
    floor_index: int
    box: tuple[int, int, int, int]
    image: Image.Image


@dataclass(frozen=True)
class PanelROI:
    floor_index: int
    rooms: dict[int, tuple[int, int, int, int]]
    doors: list[dict[str, Any]]
    stairs: list[dict[str, Any]]
    exits: list[dict[str, Any]]


@dataclass(frozen=True)
class DoorwayChannels:
    floor_index: int
    c1: int
    c2: int
    geometry_orientation: str
    gap_center: tuple[int, int]
    badge_box: tuple[int, int, int, int]
    geometry_crop: Image.Image
    badge_crop: Image.Image
    blocked_crop: Image.Image
    arrow_crop: Image.Image
    combined_raw_crop: Image.Image
    visual_evidence: dict[str, Any]


@dataclass(frozen=True)
class GraphIntegrityReport:
    json_parse_ok: bool
    schema_valid: bool
    structural_valid: bool
    graph_integrity_valid: bool
    errors: list[str]
    schema_errors: list[str]
    structural_errors: list[str]
    integrity_errors: list[str]
    distractor_intrusions: int
    uncertain_count: int
    graph: CanonicalGraph | None
    debug_graph: CanonicalGraph | None

    @property
    def can_solve(self) -> bool:
        return self.json_parse_ok and self.schema_valid and self.structural_valid and self.graph_integrity_valid and self.graph is not None


def _rid(floor_index: int, room_label: str) -> str:
    return f"F{floor_index}-{room_label}"


def _extract_json_object(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text or not raw_text.strip():
        return (None, "empty_response")
    cleaned = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.IGNORECASE))
    for slice_txt in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1] if "{" in cleaned and "}" in cleaned else ""):
        if not slice_txt:
            continue
        try:
            obj = json.loads(slice_txt)
            if isinstance(obj, dict):
                return (obj, None)
        except json.JSONDecodeError:
            pass
    return (None, "json_object_not_found")


def parse_query_from_question(task_type: str, question: str) -> dict[str, Any]:
    rm = re.search(r"\bRoom\s+([A-Z0-9]+)\b", question)
    if not rm:
        raise ValueError(f"Cannot parse start_room from question: {question!r}")
    fm = re.search(r"\bFloor\s+(\d+)\b", question)
    rlbl, fidx = rm.group(1).upper(), int(fm.group(1)) if fm else 0
    out: dict[str, Any] = {"start_room": _rid(fidx, rlbl), "start_floor": fidx, "start_label": rlbl}
    if task_type == "reachable_rooms":
        mm = re.search(r"\bwithin\s+(\d+)\s+door", question)
        if not mm:
            raise ValueError(f"Cannot parse max_transitions from question: {question!r}")
        out["max_transitions"] = int(mm.group(1))
        return out
    em = re.search(r"\bExit\s+(E\d+)\b", question)
    if not em:
        raise ValueError(f"Cannot parse exit_label from question: {question!r}")
    out["exit_label"] = em.group(1).upper()
    if task_type == "blocked_door":
        dm = re.search(r"\bDoor\s+(D\d+)\b", question)
        if not dm:
            raise ValueError(f"Cannot parse door_id from question: {question!r}")
        out["door_id"] = dm.group(1).upper()
    elif task_type == "critical_door":
        out["mode"] = "label" if "label of that door" in question.lower() else "count"
    return out


def canonicalize_scene_spec(spec_dict: dict[str, Any]) -> CanonicalGraph:
    spec = SceneSpec.model_validate(spec_dict)
    s_labels = stair_labels(spec)
    room_map = {r.id: r for r in spec.rooms}
    doors, exits, stairs = [], [], []
    for d in spec.doors:
        ra = room_map[d.a_room]
        if d.kind == "exit":
            exits.append({"exit_id": str(d.exit_label).upper(), "room_label": ra.label.upper(), "floor_index": d.floor, "state": d.state})
        elif d.kind == "internal" and d.b_room is not None:
            doors.append({"door_id": d.id.upper(), "floor_index": d.floor, "room_a": ra.label.upper(), "room_b": room_map[d.b_room].label.upper(), "direction": d.direction, "state": d.state})
        elif d.kind == "stair" and d.b_room is not None:
            rb = room_map[d.b_room]
            stairs.append({"stair_id": s_labels[d.id].upper(), "from_room": ra.label.upper(), "from_floor": ra.floor, "to_room": rb.label.upper(), "to_floor": rb.floor, "direction": d.direction, "state": d.state})
    return CanonicalGraph(floors={f.index: f.label for f in spec.floors}, rooms={(r.floor, r.label.upper()): _rid(r.floor, r.label.upper()) for r in spec.rooms}, doors=doors, exits=exits, stairs=stairs)


def _build_graph(graph: CanonicalGraph, *, directed: bool = True, extra_blocked: frozenset[str] = frozenset()) -> tuple[Any, dict[frozenset[str], list[str]]]:
    g: Any = nx.DiGraph() if directed else nx.Graph()
    pair_doors: dict[frozenset[str], list[str]] = {}
    for (fidx, _), rid in graph.rooms.items():
        g.add_node(rid, kind="room", floor=fidx)
    for ex in graph.exits:
        if ex["state"] != "blocked":
            src, tgt = _rid(ex["floor_index"], ex["room_label"]), f"EXIT::{ex['exit_id']}"
            if src in g:
                g.add_node(tgt, kind="exit", floor=ex["floor_index"])
                g.add_edge(src, tgt, door=ex["exit_id"])
    for d in graph.doors:
        if d["state"] == "blocked" or d["door_id"] in extra_blocked:
            continue
        u, v = _rid(d["floor_index"], d["room_a"]), _rid(d["floor_index"], d["room_b"])
        if u in g and v in g:
            if not directed:
                g.add_edge(u, v)
                pair_doors.setdefault(frozenset((u, v)), []).append(d["door_id"])
            else:
                if d["direction"] in ("both", "a_to_b"):
                    g.add_edge(u, v, door=d["door_id"])
                if d["direction"] in ("both", "b_to_a"):
                    g.add_edge(v, u, door=d["door_id"])
    for st in graph.stairs:
        if st["state"] == "blocked" or st["stair_id"] in extra_blocked:
            continue
        u, v = _rid(st["from_floor"], st["from_room"]), _rid(st["to_floor"], st["to_room"])
        if u in g and v in g:
            if not directed or st["direction"] in ("both", "from_to"):
                g.add_edge(u, v, door=st["stair_id"])
            if directed and st["direction"] in ("both", "to_from"):
                g.add_edge(v, u, door=st["stair_id"])
    return (g, pair_doors)


def solve_from_extracted_graph(graph: CanonicalGraph, task_type: str, question: str) -> tuple[Any | None, bool, str | None]:
    try:
        q = parse_query_from_question(task_type, question)
    except ValueError as exc:
        return (None, False, str(exc))
    start = q["start_room"]
    if (q["start_floor"], q["start_label"]) not in graph.rooms:
        return (None, False, f"missing_start_room:{start}")
    if task_type == "reachable_rooms":
        dg, _ = _build_graph(graph)
        lengths = nx.single_source_shortest_path_length(dg, start, cutoff=q["max_transitions"])
        return (sum(1 for n, dist in lengths.items() if 1 <= dist <= q["max_transitions"] and dg.nodes[n].get("kind") == "room"), True, None)
    eid = q["exit_label"]
    if not any(ex["exit_id"] == eid for ex in graph.exits):
        return (None, False, f"missing_exit:{eid}")
    target = f"EXIT::{eid}"
    if task_type in ("shortest_route", "one_way_doors", "multi_floor"):
        dg, _ = _build_graph(graph)
        if target not in dg:
            return (-1, True, None)
        try:
            return (int(nx.shortest_path_length(dg, start, target)), True, None)
        except nx.NetworkXNoPath:
            return (-1, True, None)
    if task_type == "blocked_door":
        did = q["door_id"]
        if not any(d["door_id"] == did for d in graph.doors):
            return (None, False, f"missing_queried_door:{did}")
        dg0, _ = _build_graph(graph)
        if target not in dg0 or not nx.has_path(dg0, start, target):
            return (None, False, f"exit_unreachable_before_blocking:{did}")
        dg1, _ = _build_graph(graph, extra_blocked=frozenset({did}))
        return ("Yes" if nx.has_path(dg1, start, target) else "No", True, None)
    if task_type == "critical_door":
        ug, pair_doors = _build_graph(graph, directed=False)
        ug.add_node(target)
        found = []
        for u, v in nx.bridges(ug):
            ids = pair_doors.get(frozenset((u, v)), [])
            if target not in (u, v) and len(ids) == 1:
                trial = ug.copy()
                trial.remove_edge(u, v)
                if not nx.has_path(trial, start, target):
                    found.append(ids[0])
        found.sort()
        if q["mode"] == "count":
            return (len(found), True, None)
        return (found[0], True, None) if found else (None, False, "no_critical_door_found_for_label_query")
    return (None, False, f"unsupported_task_type:{task_type}")


def _oneway_arc(door: dict[str, Any]) -> tuple[str, str] | None:
    if door["direction"] == "a_to_b":
        return (door["room_a"], door["room_b"])
    if door["direction"] == "b_to_a":
        return (door["room_b"], door["room_a"])
    return None


def score_graph_perception(pred: CanonicalGraph, gt: CanonicalGraph) -> dict[str, Any]:
    def ukey(d: dict[str, Any]) -> tuple[int, frozenset[str]]:
        return (d["floor_index"], frozenset((d["room_a"], d["room_b"])))

    pred_u = {ukey(d): d for d in pred.doors}
    gt_u = {ukey(d): d for d in gt.doors}
    pred_ex = {(e["exit_id"], e["floor_index"], e["room_label"], e["state"]) for e in pred.exits}
    gt_ex = {(e["exit_id"], e["floor_index"], e["room_label"], e["state"]) for e in gt.exits}
    skey = lambda s: (s["stair_id"], frozenset(((s["from_floor"], s["from_room"]), (s["to_floor"], s["to_room"]))), s["state"])
    pred_st, gt_st = {skey(s) for s in pred.stairs}, {skey(s) for s in gt.stairs}
    blk_gt = sum(1 for d in gt_u.values() if d["state"] == "blocked")
    blk_pred = sum(1 for k in gt_u if k in pred_u and pred_u[k]["state"] == "blocked")
    blk_tp = sum(1 for k, g in gt_u.items() if g["state"] == "blocked" and k in pred_u and pred_u[k]["state"] == "blocked")
    exact = set(pred.floors) == set(gt.floors) and set(pred.rooms) == set(gt.rooms) and pred_ex == gt_ex and pred_st == gt_st and set(pred_u) == set(gt_u) and all(pred_u[k]["state"] == gt_u[k]["state"] and _oneway_arc(pred_u[k]) == _oneway_arc(gt_u[k]) for k in gt_u)
    return {"floors": prf1(len(set(pred.floors) & set(gt.floors)), len(pred.floors), len(gt.floors)), "rooms": prf1(len(set(pred.rooms) & set(gt.rooms)), len(pred.rooms), len(gt.rooms)), "door_ids": prf1(len({d["door_id"] for d in pred.doors} & {d["door_id"] for d in gt.doors}), len({d["door_id"] for d in pred.doors}), len({d["door_id"] for d in gt.doors})), "undirected_doors": prf1(len(set(pred_u) & set(gt_u)), len(pred_u), len(gt_u)), "exits": prf1(len(pred_ex & gt_ex), len(pred_ex), len(gt_ex)), "stairs": prf1(len(pred_st & gt_st), len(pred_st), len(gt_st)), "blocked_doors": prf1(blk_tp, blk_pred, blk_gt), "exact_graph_match": exact}


def segment_floor_panels(image: Image.Image) -> list[FloorPanelCrop]:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    h, w, _ = arr.shape
    active_rows = (arr.min(axis=2) < 242).sum(axis=1) > 0
    blocks, start, in_blk = [], 0, False
    for y, act in enumerate(active_rows):
        if act and not in_blk:
            in_blk, start = True, y
        elif not act and in_blk:
            in_blk = False
            blocks.append((start, y))
    if in_blk:
        blocks.append((start, h))
    majors = [(s, e) for s, e in blocks if e - s >= 120]
    if not majors:
        return [FloorPanelCrop(0, (0, 0, w, h), rgb)]
    headers = [next((bs for bs, be in blocks if be <= ms and ms - be <= 25 and be - bs <= 30), ms) for ms, _ in majors]
    crops = []
    for idx, ((ms, me), hdr) in enumerate(zip(majors, headers)):
        y0 = max(0, hdr - 14, (majors[idx - 1][1] + hdr) // 2 if idx > 0 else 0)
        y1 = min(h, me + 20, (me + headers[idx + 1]) // 2 if idx < len(majors) - 1 else h)
        box = (0, int(y0), int(w), int(y1))
        crops.append(FloorPanelCrop(idx, box, rgb.crop(box)))
    return crops


def _analyze_panel(panel_img: Image.Image) -> dict[str, Any]:
    rgb = panel_img.convert("RGB")
    arr = np.asarray(rgb)
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
    dark = ((arr.max(axis=2) < 85) & (arr.max(axis=2).astype(np.int16) - arr.min(axis=2).astype(np.int16) < 25)).astype(np.uint8)
    hw = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 22), np.uint8))
    vw = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((22, 1), np.uint8))
    hc = cv2.morphologyEx(hw, cv2.MORPH_CLOSE, np.ones((1, 36), np.uint8))
    vc = cv2.morphologyEx(vw, cv2.MORPH_CLOSE, np.ones((36, 1), np.uint8))
    walls = cv2.dilate(np.clip(hc + vc, 0, 1).astype(np.uint8), np.ones((3, 3), np.uint8))
    nc, cmap, st_c, _ = cv2.connectedComponentsWithStats((1 - walls).astype(np.uint8), connectivity=4)
    border = set(cmap[0, :]) | set(cmap[-1, :]) | set(cmap[:, 0]) | set(cmap[:, -1])
    room_bboxes = {int(c): tuple(int(st_c[c][k]) for k in range(4)) for c in range(1, nc) if c not in border and int(st_c[c][4]) >= 1200}
    bmask = ((r >= 225) & (g >= 220) & (r - b >= 6) & (g - b >= 4)).astype(np.uint8) * 255
    nb, _, st_b, _ = cv2.connectedComponentsWithStats(bmask)
    badges = sorted([(int(st_b[i][0]), int(st_b[i][1]), int(st_b[i][2]), int(st_b[i][3])) for i in range(1, nb) if 10 <= st_b[i][2] <= 60 and 8 <= st_b[i][3] <= 35 and st_b[i][4] >= 80], key=lambda t: (t[1] // 20, t[0]))
    return {"rgb": rgb, "arr": arr, "r": r, "g": g, "b": b, "h": h, "w": w, "cmap": cmap, "rooms": room_bboxes, "badges": badges, "v_gaps": ((vc == 1) & (vw == 0)).astype(np.uint8), "h_gaps": ((hc == 1) & (hw == 0)).astype(np.uint8)}


def extract_panel_rois_m38b(panel_img: Image.Image, *, floor_index: int = 0) -> PanelROI:
    ctx = _analyze_panel(panel_img)
    r, g, b, h, w, cmap, rooms = ctx["r"], ctx["g"], ctx["b"], ctx["h"], ctx["w"], ctx["cmap"], ctx["rooms"]
    doors = []
    for bx, by, bw, bh in ctx["badges"]:
        cx, cy = bx + bw // 2, by + bh // 2
        y0, y1, x0, x1 = max(0, cy - 48), min(h, cy + 48), max(0, cx - 48), min(w, cx + 48)
        best = None
        for axis, gmask in (("vertical", ctx["v_gaps"]), ("horizontal", ctx["h_gaps"])):
            ys, xs = np.where(gmask[y0:y1, x0:x1] > 0)
            if len(xs) == 0:
                continue
            pts = np.column_stack((xs + x0, ys + y0))
            d2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
            idx = int(np.argmin(d2))
            gx, gy, dist = int(pts[idx, 0]), int(pts[idx, 1]), float(d2[idx] ** 0.5)
            c1 = c2 = 0
            for step in range(4, 24, 2):
                if axis == "vertical":
                    c1 = c1 or (int(cmap[gy, gx - step]) if gx - step >= 0 else 0)
                    c2 = c2 or (int(cmap[gy, gx + step]) if gx + step < w else 0)
                else:
                    c1 = c1 or (int(cmap[gy - step, gx]) if gy - step >= 0 else 0)
                    c2 = c2 or (int(cmap[gy + step, gx]) if gy + step < h else 0)
            if c1 in rooms and c2 in rooms and c1 != c2 and (best is None or dist < best["dist"]):
                best = {"dist": dist, "axis": axis, "c1": c1, "c2": c2, "badge": (bx, by, bw, bh), "gap": (gx, gy), "crop_box": (max(0, min(bx - 30, gx - 34)), max(0, min(by - 30, gy - 34)), min(w, max(bx + bw + 30, gx + 34)), min(h, max(by + bh + 30, gy + 34)))}
        if best is not None:
            doors.append(best)
    smask = cv2.dilate(((r > g + 8) & (b - r >= 18) & (b >= 110)).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    ns, _, st_s, _ = cv2.connectedComponentsWithStats(smask)
    stairs = [{"cid": int(cmap[int(y + sh // 2), int(x + sw // 2)]), "crop_box": (max(0, int(x) - 10), max(0, int(y) - 10), min(w, int(x + sw) + 10), min(h, int(y + sh) + 10))} for i in range(1, ns) for x, y, sw, sh, area in [st_s[i]] if 15 <= sw <= 65 and 15 <= sh <= 65 and area >= 120 and int(cmap[int(y + sh // 2), int(x + sw // 2)]) in rooms]
    emask = cv2.dilate(((g - b >= 15) & (g - r >= 35) & (g >= 75) & (r < 90)).astype(np.uint8) * 255, np.ones((23, 23), np.uint8))
    ne, _, st_e, _ = cv2.connectedComponentsWithStats(emask)
    exits = []
    for i in range(1, ne):
        x, y, ew, eh, area = st_e[i]
        if (floor_index > 0 and y <= 3) or not (15 <= ew <= 110 and 12 <= eh <= 90 and area >= 150):
            continue
        vals, cnts = np.unique(cmap[y : y + eh, x : x + ew], return_counts=True)
        inside = [(int(c), int(v)) for v, c in zip(vals, cnts) if int(v) in rooms]
        if inside:
            exits.append({"cid": max(inside)[1], "crop_box": (max(0, int(x) - 12), max(0, int(y) - 12), min(w, int(x + ew) + 12), min(h, int(y + eh) + 12))})
    return PanelROI(floor_index, rooms, doors, stairs, exits)


def _crop_room_center_image(panel_img: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    rx, ry, rw, rh = bbox
    x0, y0 = rx + int(0.18 * rw), ry + int(0.18 * rh)
    rc = panel_img.crop((x0, y0, max(x0 + 16, rx + int(0.82 * rw)), max(y0 + 16, ry + int(0.82 * rh))))
    if max(rc.size) > 256:
        rc.thumbnail((256, 256), Image.Resampling.BILINEAR)
    elif min(rc.size) < 72:
        rc = rc.resize((rc.width * 2, rc.height * 2), Image.Resampling.NEAREST)
    return rc


def _upscale_pad(crop: Image.Image, scale: int, pad: int) -> Image.Image:
    res = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS) if scale != 1 else crop.copy()
    canvas = Image.new("RGB", (res.width + 2 * pad, res.height + 2 * pad), (255, 255, 255))
    canvas.paste(res, (pad, pad))
    return canvas


def _build_badge_suppressed_panel(arr: np.ndarray, badge_pairs: list[tuple[tuple[int, int, int, int], tuple[int, int]]]) -> np.ndarray:
    masked = arr.copy()
    h, w, _ = masked.shape
    for (bx, by, bw, bh), _ in badge_pairs:
        px0, py0, px1, py1 = max(0, bx - 8), max(0, by - 8), min(w, bx + bw + 8), min(h, by + bh + 8)
        patch = arr[py0:py1, px0:px1]
        pr, pg, pb = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
        neutral = (pr >= 225) & (pg >= 225) & (pb >= 225) & (pb - pr >= -2) & (pb - pr <= 20)
        med = np.median(patch[neutral], axis=0) if np.any(neutral) else np.array([248, 250, 253])
        fill = (int(med[0]), int(med[1]), int(med[2]))
        x0, y0, x1, y1 = max(0, bx - 2), max(0, by - 2), min(w, bx + bw + 2), min(h, by + bh + 2)
        sub = masked[y0:y1, x0:x1]
        sr, sg, sb = sub[:, :, 0].astype(np.int16), sub[:, :, 1].astype(np.int16), sub[:, :, 2].astype(np.int16)
        keep = ((sr - sg >= 45) & (sr >= 130)) | ((sb - sr >= 40) & (sb >= 120)) | ((sg - sr >= 30) & (sg >= 100)) | ((sr > sg + 8) & (sb - sr >= 18) & (sb >= 110))
        sub[~keep] = fill
    return masked


def extract_doorway_channels_from_panel(panel_img: Image.Image, *, floor_index: int = 0) -> tuple[PanelROI, list[DoorwayChannels]]:
    roi = extract_panel_rois_m38b(panel_img, floor_index=floor_index)
    rgb = panel_img.convert("RGB")
    arr = np.asarray(rgb)
    h, w, _ = arr.shape
    pairs = [(d["badge"], d["gap"]) for d in roi.doors if "badge" in d]
    masked_panel = Image.fromarray(_build_badge_suppressed_panel(arr, pairs))
    channels = []
    for d in roi.doors:
        bx, by, bw, bh = d.get("badge", (d["crop_box"][0] + 4, d["crop_box"][1] + 4, 24, 16))
        gx, gy = d.get("gap", ((d["crop_box"][0] + d["crop_box"][2]) // 2, (d["crop_box"][1] + d["crop_box"][3]) // 2))
        badge_crop = _upscale_pad(rgb.crop((max(0, bx - 1), max(0, by - 1), min(w, bx + bw + 1), min(h, by + bh + 1))), 3, 14)
        blk_raw = masked_panel.crop((max(0, gx - 18), max(0, gy - 18), min(w, gx + 18), min(h, gy + 18)))
        blocked_crop = _upscale_pad(blk_raw, 4, 10)
        sym_raw = masked_panel.crop((max(0, gx - 32), max(0, gy - 32), min(w, gx + 32), min(h, gy + 32)))
        geometry_crop = _upscale_pad(sym_raw, 3, 10)
        arrow_crop = geometry_crop.copy()
        combined_raw = rgb.crop(d["crop_box"])
        ba = np.asarray(blk_raw.convert("RGB"))
        br, bg, bb = ba[:, :, 0].astype(np.int16), ba[:, :, 1].astype(np.int16), ba[:, :, 2].astype(np.int16)
        red_mask = (br >= 145) & (br - bg >= 55) & (br - bb >= 55)
        aa = np.asarray(sym_raw.convert("RGB"))
        ar, ag, ab = aa[:, :, 0].astype(np.int16), aa[:, :, 1].astype(np.int16), aa[:, :, 2].astype(np.int16)
        bmask = (ab >= 140) & (ab - ar >= 55) & (ag - ar >= 25) & (ar <= 80)
        mid_x, mid_y = aa.shape[1] // 2, aa.shape[0] // 2
        sa, sb = (int(bmask[:, :mid_x].sum()), int(bmask[:, mid_x:].sum())) if d["axis"] == "vertical" else (int(bmask[:mid_y, :].sum()), int(bmask[mid_y:, :].sum()))
        ev = {
            "red_px": int(red_mask.sum()),
            "blocked_bg_px": int(((br >= 225) & (br - bg >= 12) & (br - bb >= 12) & ~red_mask).sum()),
            "blue_px": int(bmask.sum()),
            "blue_side_a_px": sa,
            "blue_side_b_px": sb,
            "crop_hashes": {k: sha256_bytes(encode_png_bytes(im)) for k, im in (("geometry_sha256", geometry_crop), ("badge_sha256", badge_crop), ("blocked_sha256", blocked_crop), ("arrow_sha256", arrow_crop))},
        }
        channels.append(DoorwayChannels(floor_index, int(d["c1"]), int(d["c2"]), f"{d['axis']}_wall", (gx, gy), (bx, by, bw, bh), geometry_crop, badge_crop, blocked_crop, arrow_crop, combined_raw, ev))
    return (roi, channels)


def extract_confidence_from_logprobs(response_structure: dict[str, Any] | None) -> float | None:
    rows = ((response_structure or {}).get("ollama_telemetry") or {}).get("logprobs")
    vals = [float(x["logprob"]) for x in rows if isinstance(x, dict) and isinstance(x.get("logprob"), (int, float))] if isinstance(rows, list) else []
    return round(min(1.0, max(0.0, math.exp(sum(vals) / len(vals)))), 4) if vals else None


def parse_separated_doorway_observations(*, door_ch: DoorwayChannels, badge_raw: str | None, blocked_raw: str | None, arrow_raw: str | None, badge_conf: float | None = None, blocked_conf: float | None = None, arrow_conf: float | None = None, enforce_evidence_consistency: bool = True) -> dict[str, Any]:
    b_obj, _ = _extract_json_object(badge_raw)
    k_obj, _ = _extract_json_object(blocked_raw)
    a_obj, _ = _extract_json_object(arrow_raw)
    raw_did = str((b_obj or {}).get("door_id") or "").strip().upper()
    door_id = raw_did if b_obj and raw_did and not b_obj.get("uncertain", False) and raw_did != "UNKNOWN" else "unknown"
    blk = str((k_obj or {}).get("blocked_state") or (k_obj or {}).get("state") or "uncertain").strip().lower()
    blk = blk if blk in ("open", "blocked", "uncertain") else "uncertain"
    px = door_ch.visual_evidence
    red_px, blue_px, notes = int(px.get("red_px", 0)), int(px.get("blue_px", 0)), []
    if enforce_evidence_consistency:
        if blk == "blocked" and red_px < 15:
            blk = "uncertain"
            notes.append(f"contradiction_blocked_vlm_with_red_px={red_px}")
        elif blk == "open" and red_px >= 60:
            blk = "uncertain"
            notes.append(f"contradiction_open_vlm_with_red_px={red_px}")
    arr = str((a_obj or {}).get("direction") or (a_obj or {}).get("arrow") or "uncertain").strip().lower()
    dstate = "a_to_b" if arr in ("pointing_right", "pointing_down", "left_to_right", "top_to_bottom") else ("b_to_a" if arr in ("pointing_left", "pointing_up", "right_to_left", "bottom_to_top") else ("both" if arr == "none" else "uncertain"))
    if enforce_evidence_consistency:
        if dstate in ("a_to_b", "b_to_a") and blue_px < 15:
            dstate = "uncertain"
            notes.append(f"contradiction_oneway_vlm_with_blue_px={blue_px}")
        elif dstate == "both" and blue_px >= 60:
            dstate = "uncertain"
            notes.append(f"contradiction_none_vlm_with_blue_px={blue_px}")
    confs = [c for c in (badge_conf, blocked_conf, arrow_conf) if c is not None]
    return {
        "parse_ok": b_obj is not None and k_obj is not None and a_obj is not None,
        "floor_index": door_ch.floor_index,
        "c1": door_ch.c1,
        "c2": door_ch.c2,
        "door_id": door_id,
        "endpoint_a": None,
        "endpoint_b": None,
        "geometry_orientation": door_ch.geometry_orientation,
        "blocked_state": blk,
        "direction_state": dstate,
        "visual_evidence": {**px, "consistency_notes": notes},
        "confidence": round(min(confs), 4) if confs else None,
    }


def _canon_pair_dir(door: dict[str, Any] | None) -> tuple[str, tuple[str, str] | None]:
    if not door:
        return ("unknown", None)
    ra, rb, d_raw = str(door.get("room_a") or "").upper(), str(door.get("room_b") or "").upper(), str(door.get("direction") or "").lower()
    if d_raw == "both":
        return ("bidirectional", None)
    if d_raw not in ("a_to_b", "b_to_a"):
        return ("unknown", None)
    arc = (ra, rb) if d_raw == "a_to_b" else (rb, ra)
    u, v = sorted((ra, rb))
    return ("a_to_b" if arc == (u, v) else "b_to_a", arc)


def compute_unconditional_oneway_stats(pred: CanonicalGraph | None, gt: CanonicalGraph) -> dict[str, Any]:
    gt_map = {(int(d["floor_index"]), frozenset((d["room_a"], d["room_b"]))): d for d in gt.doors}
    pred_map: dict[tuple[int, frozenset[str]], list[dict[str, Any]]] = {}
    for d in (pred.doors if pred else []):
        pred_map.setdefault((int(d["floor_index"]), frozenset((d["room_a"], d["room_b"]))), []).append(d)
    conf = {g: {p: 0 for p in ONEWAY_CLASSES} for g in ("bidirectional", "a_to_b", "b_to_a")}
    tp = fp = fn = rev = drop = fp_bi = 0
    for key, gd in gt_map.items():
        g_cls, g_arc = _canon_pair_dir(gd)
        p_cls, p_arc = _canon_pair_dir(pred_map.get(key, [None])[0])
        conf[g_cls][p_cls] += 1
        if g_arc is None and p_arc is not None:
            fp, fp_bi = fp + 1, fp_bi + 1
        elif g_arc is not None:
            if p_arc is None:
                fn, drop = fn + 1, drop + 1
            elif p_arc == g_arc:
                tp += 1
            elif p_arc == (g_arc[1], g_arc[0]):
                rev, fp, fn = rev + 1, fp + 1, fn + 1
            else:
                fn += 1
    fp += sum(1 for k, plist in pred_map.items() if k not in gt_map for pd in plist if _canon_pair_dir(pd)[1] is not None)
    return {**prf1(tp, tp + fp, tp + fn), "reversed": rev, "dropped_arrow": drop, "fp_on_bidirectional_doors": fp_bi, "confusion_matrix": conf}


def compute_strict_answer_correctness(*, report: GraphIntegrityReport, dispatch_res: dict[str, Any], gt_answer: Any, answer_type: str) -> dict[str, Any]:
    pred = dispatch_res["answer"]
    if not dispatch_res["solver_executed"] or pred is None:
        return {"raw_answer_match": False, "strict_e2e_correct": False}
    try:
        match = (int(pred) == int(gt_answer)) if answer_type == "int" else (str(pred).strip().upper() == str(gt_answer).strip().upper())
    except (TypeError, ValueError):
        match = False
    return {"raw_answer_match": match, "strict_e2e_correct": bool(report.can_solve and match)}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_canonical_graph_integrity(graph: CanonicalGraph) -> list[str]:
    errs: list[str] = []
    floors = set(graph.floors)
    if not floors:
        errs.append("missing_floors")
    if len(graph.rooms) < 2:
        errs.append("too_few_rooms")
    for fidx, rlbl in sorted(graph.rooms):
        if fidx not in floors:
            errs.append(f"missing_floor_ref_room:{fidx}:{rlbl}")
    seen_d: set[str] = set()
    for d in graph.doors:
        did, fidx = str(d.get("door_id") or "").upper(), d.get("floor_index")
        if _OBJ_ID_RE.match(did):
            errs.append(f"distractor_in_doors:{did}")
            continue
        if not _DOOR_ID_RE.match(did):
            errs.append(f"invalid_door_id:{did}")
            continue
        if did in seen_d:
            errs.append(f"duplicate_door_id:{did}")
        seen_d.add(did)
        ra, rb = norm_room_label(d.get("room_a")), norm_room_label(d.get("room_b"))
        if ra == rb:
            errs.append(f"self_loop_door:{did}:{ra}")
        for r in (ra, rb):
            if (fidx, r) not in graph.rooms:
                errs.append(f"unknown_door_room:{did}:{fidx}:{r}")
        for fld, allowed, tag in (("direction", ALLOWED_DOOR_DIRECTIONS, "door_direction"), ("state", ALLOWED_DOOR_STATES, "door_state")):
            val = str(d.get(fld) or "").lower()
            if val not in allowed:
                errs.append(f"{'uncertain' if val in UNCERTAIN_VALUES else 'invalid'}_{tag}:{did}:{val}")
    if not graph.exits:
        errs.append("missing_exits")
    seen_e: set[str] = set()
    for ex in graph.exits:
        eid, fidx, rlbl = str(ex.get("exit_id") or "").upper(), ex.get("floor_index"), norm_room_label(ex.get("room_label"))
        if _OBJ_ID_RE.match(eid):
            errs.append(f"distractor_in_exits:{eid}")
        elif not _EXIT_ID_RE.match(eid):
            errs.append(f"invalid_exit_id:{eid}")
        else:
            if eid in seen_e:
                errs.append(f"duplicate_exit_id:{eid}")
            seen_e.add(eid)
            if (fidx, rlbl) not in graph.rooms:
                errs.append(f"unknown_exit_room:{eid}:{fidx}:{rlbl}")
            if str(ex.get("state") or "").lower() not in ALLOWED_DOOR_STATES:
                errs.append(f"invalid_exit_state:{eid}:{ex.get('state')}")
    if len(floors) >= 2 and not graph.stairs:
        errs.append("missing_multi_floor_stairs")
    seen_s, seen_sp = set(), set()
    for st in graph.stairs:
        sid = str(st.get("stair_id") or "").upper()
        if sid in seen_s:
            errs.append(f"duplicate_stair_id:{sid}")
        seen_s.add(sid)
        ff, tf, fr, tr = st.get("from_floor"), st.get("to_floor"), norm_room_label(st.get("from_room")), norm_room_label(st.get("to_room"))
        if _is_int(ff) and _is_int(tf):
            if abs(ff - tf) != 1:
                errs.append(f"non_adjacent_stair_floors:{sid}:{ff}->{tf}")
            pair = frozenset(((ff, fr), (tf, tr)))
            if pair in seen_sp:
                errs.append(f"duplicate_stair_connection:{sid}:{sorted(pair)}")
            seen_sp.add(pair)
        if (ff, fr) not in graph.rooms or (tf, tr) not in graph.rooms:
            errs.append(f"unknown_stair_room:{sid}")
    return errs


def _finalize_report(floors: dict[int, str], rooms: dict[tuple[int, str], str], doors: list[dict[str, Any]], exits: list[dict[str, Any]], stairs: list[dict[str, Any]], schema_errs: list[str], struct_errs: list[str], json_ok: bool, intrusions: int, uncertain: int) -> GraphIntegrityReport:
    dbg = CanonicalGraph(floors=floors, rooms=rooms, doors=doors, exits=exits, stairs=stairs)
    i_errs = validate_canonical_graph_integrity(dbg)
    comb = list(dict.fromkeys(struct_errs + i_errs))
    s_ok = json_ok and not schema_errs
    st_ok = s_ok and not comb
    return GraphIntegrityReport(json_ok, s_ok, st_ok, st_ok, list(dict.fromkeys(schema_errs + comb)), schema_errs, comb, i_errs, intrusions, uncertain, dbg if st_ok else None, dbg)


def validate_graph_dict_strict(raw_json: dict[str, Any] | None) -> GraphIntegrityReport:
    if not isinstance(raw_json, dict):
        return GraphIntegrityReport(False, False, False, False, ["non_object_or_unparsed"], ["non_object_or_unparsed"], [], [], 0, 0, None, None)
    s_err = [f"missing_or_nonlist:{k}" for k in ("floors", "rooms", "doors", "exits", "stairs") if not isinstance(raw_json.get(k), list)]
    if s_err:
        return GraphIntegrityReport(True, False, False, False, s_err, s_err, [], [], 0, 0, None, None)
    st_err, floors, rooms, doors, exits, stairs, intr, unc = [], {}, {}, [], [], [], 0, 0
    for f in raw_json["floors"]:
        if isinstance(f, dict) and _is_int(f.get("floor_index")) and f["floor_index"] >= 0:
            floors[f["floor_index"]] = str(f.get("floor_label") or f"Floor {f['floor_index']}").strip()
        else:
            s_err.append("invalid_floor_entry")
    for r in raw_json["rooms"]:
        if not isinstance(r, dict) or not _is_int(r.get("floor_index")):
            s_err.append("invalid_room_entry")
            continue
        lbl = norm_room_label(r.get("room_label") or r.get("room_id"))
        if _OBJ_ID_RE.match(lbl):
            intr += 1
            st_err.append(f"distractor_in_rooms:{lbl}")
        elif lbl:
            rooms[r["floor_index"], lbl] = _rid(r["floor_index"], lbl)
    for d in raw_json["doors"]:
        if isinstance(d, dict) and _is_int(d.get("floor_index")):
            unc += sum(1 for k in ("direction", "state") if str(d.get(k) or "").lower() in UNCERTAIN_VALUES)
            doors.append({"door_id": str(d.get("door_id") or "").upper(), "floor_index": d["floor_index"], "room_a": norm_room_label(d.get("room_a")), "room_b": norm_room_label(d.get("room_b")), "direction": str(d.get("direction") or "").lower(), "state": str(d.get("state") or "").lower()})
        else:
            s_err.append("invalid_door_entry")
    for ex in raw_json["exits"]:
        if isinstance(ex, dict) and _is_int(ex.get("floor_index")):
            exits.append({"exit_id": str(ex.get("exit_id") or "").upper(), "room_label": norm_room_label(ex.get("room_id") or ex.get("room_label")), "floor_index": ex["floor_index"], "state": str(ex.get("state") or "").lower()})
        else:
            s_err.append("invalid_exit_entry")
    for st in raw_json["stairs"]:
        if isinstance(st, dict) and _is_int(st.get("from_floor")) and _is_int(st.get("to_floor")):
            stairs.append({"stair_id": str(st.get("stair_id") or "").upper(), "from_room": norm_room_label(st.get("from_room")), "from_floor": st["from_floor"], "to_room": norm_room_label(st.get("to_room")), "to_floor": st["to_floor"], "direction": str(st.get("direction") or "both").lower(), "state": str(st.get("state") or "").lower()})
        else:
            s_err.append("invalid_stair_entry")
    did_set = {d["door_id"] for d in doors}
    for ref in raw_json.get("blocked_doors") or []:
        rid = str(ref or "").strip().upper()
        if not _DOOR_ID_RE.match(rid) or rid not in did_set:
            st_err.append(f"invalid_blocked_door_ref:{rid}")
    return _finalize_report(floors, rooms, doors, exits, stairs, s_err, st_err, True, intr, unc)


def assemble_and_validate_m311_panels(panels: list[dict[str, Any]]) -> GraphIntegrityReport:
    s_err, st_err, floors, rooms, doors, exits, s_terms = [], [], {}, {}, [], [], {}
    json_ok, intr, unc, multi = True, 0, 0, len(panels) >= 2
    for pan in panels:
        fidx = pan.get("floor_index")
        if not _is_int(fidx) or fidx < 0:
            s_err.append(f"invalid_floor_index:{fidx}")
            continue
        floors[fidx] = f"Floor {fidx}"
        cid_lbl: dict[int, str] = {}
        for rrow in pan.get("rooms", []):
            obj = _extract_json_object(rrow["raw_text"])[0] if "raw_text" in rrow else rrow
            if obj is None:
                json_ok = False
                s_err.append(f"floor_{fidx}:room_unparsed")
                continue
            lbl = norm_room_label(obj.get("room_letter") or obj.get("room"))
            if lbl and not _OBJ_ID_RE.match(lbl):
                cid_lbl[int(rrow["cid"])] = lbl
                rooms[fidx, lbl] = _rid(fidx, lbl)
        for drow in pan.get("doors", []):
            if drow.get("parse_ok") is False:
                json_ok = False
                s_err.append(f"floor_{fidx}:door_unparsed")
                continue
            did = str(drow.get("door_id") or "").strip().upper()
            r1 = norm_room_label(drow.get("endpoint_a") or (cid_lbl.get(int(drow["c1"])) if "c1" in drow else ""))
            r2 = norm_room_label(drow.get("endpoint_b") or (cid_lbl.get(int(drow["c2"])) if "c2" in drow else ""))
            bs, ds = str(drow.get("blocked_state") or "").lower(), str(drow.get("direction_state") or "").lower()
            unc += int(did.lower() in UNCERTAIN_VALUES) + int(bs in UNCERTAIN_VALUES) + int(ds in UNCERTAIN_VALUES)
            doors.append({"door_id": did, "floor_index": drow.get("floor_index", fidx), "room_a": r1, "room_b": r2, "direction": ds, "state": bs})
        for erow in pan.get("exits", []):
            obj = _extract_json_object(erow["raw_text"])[0] if "raw_text" in erow else erow
            if obj is None:
                json_ok = False
                continue
            rlbl = norm_room_label(cid_lbl.get(int(erow["cid"])) if "cid" in erow else obj.get("room_label"))
            exits.append({"exit_id": str(obj.get("exit_id") or "").upper(), "room_label": rlbl, "floor_index": int(erow.get("floor_index", fidx)), "state": str(obj.get("state") or "open").lower()})
        if multi:
            for srow in pan.get("stairs", []):
                obj = _extract_json_object(srow["raw_text"])[0] if "raw_text" in srow else srow
                if obj is None:
                    json_ok = False
                    continue
                sid = str(obj.get("stair_id") or "").upper()
                rlbl = norm_room_label(cid_lbl.get(int(srow["cid"])) if "cid" in srow else obj.get("room_label"))
                if sid and rlbl:
                    s_terms.setdefault(sid, []).append({"floor": int(srow.get("floor_index", fidx)), "room": rlbl, "state": str(obj.get("state") or "open").lower()})
    stairs = []
    for sid, ends in sorted(s_terms.items()):
        ends_s = sorted(ends, key=lambda e: e["floor"])
        flist = [e["floor"] for e in ends_s]
        if len(flist) != len(set(flist)):
            st_err.append(f"duplicate_stair_connector_same_floor:{sid}:{flist}")
        elif len(ends_s) != 2:
            st_err.append(f"unpaired_stair_terminal:{sid}")
        else:
            lo, hi = ends_s
            stairs.append({"stair_id": sid, "from_room": lo["room"], "from_floor": lo["floor"], "to_room": hi["room"], "to_floor": hi["floor"], "direction": "both", "state": "blocked" if "blocked" in (lo["state"], hi["state"]) else "open"})
    return _finalize_report(floors, rooms, doors, exits, stairs, s_err, st_err, json_ok, intr, unc)


def dispatch_solver_with_integrity_gate(report: GraphIntegrityReport, *, task_type: str, question: str, solver_fn: Callable[[CanonicalGraph, str, str], tuple[Any | None, bool, str | None]] = solve_from_extracted_graph) -> dict[str, Any]:
    if not report.can_solve or report.graph is None:
        return {"status": "invalid_graph_blocked", "solver_executed": False, "answer": None, "solver_error": "structural_validation_failed", "validation_errors": list(report.errors)}
    try:
        q = parse_query_from_question(task_type, question)
    except ValueError as exc:
        return {"status": "invalid_query_blocked", "solver_executed": False, "answer": None, "solver_error": str(exc), "validation_errors": [str(exc)]}
    if task_type == "blocked_door" and not any(d["door_id"] == q["door_id"] for d in report.graph.doors):
        return {"status": "invalid_blocked_door_reference", "solver_executed": False, "answer": None, "solver_error": f"invalid_blocked_door_reference:{q['door_id']}", "validation_errors": [f"invalid_blocked_door_reference:{q['door_id']}"]}
    ans, exec_ok, err = solver_fn(report.graph, task_type, question)
    return {"status": "solved" if exec_ok else "solver_error", "solver_executed": bool(exec_ok), "answer": ans, "solver_error": err, "validation_errors": list(report.errors)}


def run_m311_dataset_eval(*, dataset_dir: Path, pred_path: Path, model: str = QWEN_INSTRUCT_TAG, temperature: float = 0.0, seed: int = 42, evaluators: dict[str, Any] | None = None, resume: bool = True, max_tasks: int | None = None) -> dict[str, Any]:
    raw_tasks = load_jsonl(dataset_dir / "tasks.jsonl")[:max_tasks]
    blinded = load_blinded_tasks(dataset_dir)[:max_tasks]
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    completed = {r["task_id"]: r for r in (load_jsonl(pred_path) if resume and pred_path.exists() else []) if r.get("task_id")}
    if evaluators is None:
        cfg: dict[str, Any] = {"model": model, "num_ctx": 4096, "temperature": temperature, "seed": seed, "logprobs": True, "format_json": True, "collect_ps_every_call": False, "base_url": DEFAULT_OLLAMA_BASE_URL}
        evaluators = {k: OllamaEvaluator(max_tokens=mt, system_prompt=sp, **cfg) for k, mt, sp in (("room", 30, M38B_ROOM_SYS), ("badge", 25, M311_BADGE_SYS), ("blocked", 25, M311_BLOCKED_SYS), ("arrow", 25, M311_ARROW_SYS), ("stair", 30, M38B_STAIR_SYS), ("exit", 30, M38B_EXIT_SYS))}
    for bt in blinded:
        if bt.id in completed:
            continue
        panels, tot_lat = [], 0.0
        for crop in segment_floor_panels(Image.open(bt.image_path)):
            roi, chs = extract_doorway_channels_from_panel(crop.image, floor_index=crop.floor_index)
            r_out, cid_lbl = [], {}
            for cid, bbox in roi.rooms.items():
                inf = evaluators["room"].infer_prompt(prompt_text="Read the single uppercase room letter shown in the center.", image_bytes=encode_png_bytes(_crop_room_center_image(crop.image, bbox)))
                tot_lat += float(inf.latency_ms or 0.0)
                robj = _extract_json_object(inf.raw_text)[0] or {}
                rl = str(robj.get("room_letter") or robj.get("room") or "").strip().upper()
                if rl:
                    cid_lbl[int(cid)] = rl
                r_out.append({"cid": cid, "raw_text": inf.raw_text, "error": inf.error})
            d_out = []
            for ch in chs:
                bi = evaluators["badge"].infer_prompt(prompt_text="Read the D# identifier in this beige pill crop.", image_bytes=encode_png_bytes(ch.badge_crop))
                ci = evaluators["blocked"].infer_prompt(prompt_text="Inspect only the doorway gap for a bold red X.", image_bytes=encode_png_bytes(ch.blocked_crop))
                dp = 'Vertical wall (left vs right): allowed direction enums are "none", "pointing_right", "pointing_left", or "uncertain".' if ch.geometry_orientation == "vertical_wall" else 'Horizontal wall (top vs bottom): allowed direction enums are "none", "pointing_down", "pointing_up", or "uncertain".'
                ai = evaluators["arrow"].infer_prompt(prompt_text=dp, image_bytes=encode_png_bytes(ch.arrow_crop))
                tot_lat += sum(float(x.latency_ms or 0.0) for x in (bi, ci, ai))
                obs = parse_separated_doorway_observations(door_ch=ch, badge_raw=bi.raw_text, blocked_raw=ci.raw_text, arrow_raw=ai.raw_text, badge_conf=extract_confidence_from_logprobs(bi.response_structure), blocked_conf=extract_confidence_from_logprobs(ci.response_structure), arrow_conf=extract_confidence_from_logprobs(ai.response_structure))
                obs["endpoint_a"], obs["endpoint_b"] = cid_lbl.get(ch.c1), cid_lbl.get(ch.c2)
                d_out.append(obs)
            s_out = [{"cid": s["cid"], "raw_text": evaluators["stair"].infer_prompt(prompt_text="Read the purple S# staircase ID (e.g. S1..S4) and open/blocked state.", image_bytes=encode_png_bytes(_upscale_pad(crop.image.crop(s["crop_box"]), 4, 0))).raw_text} for s in roi.stairs]
            e_out = [{"cid": e["cid"], "raw_text": evaluators["exit"].infer_prompt(prompt_text="Read the exit ID (E1/E2) and state (open unless a red X appears).", image_bytes=encode_png_bytes(crop.image.crop(e["crop_box"]).resize((crop.image.crop(e["crop_box"]).width * 3, crop.image.crop(e["crop_box"]).height * 3), Image.Resampling.BICUBIC))).raw_text} for e in roi.exits]
            panels.append({"floor_index": crop.floor_index, "rooms": r_out, "doors": d_out, "stairs": s_out, "exits": e_out})
        completed[bt.id] = {"task_id": bt.id, "task_type": bt.task_type, "difficulty": bt.difficulty, "image_sha256": bt.image_sha256, "model": model, "num_segmented_floors": len(panels), "panels": panels, "latency_ms": round(tot_lat, 2)}
        pred_path.write_text("\n".join(json.dumps(completed[t.id], ensure_ascii=True) for t in blinded if t.id in completed) + "\n", encoding="utf-8")
    rows = []
    for gt in raw_tasks:
        rec = completed.get(gt["id"])
        if not rec:
            continue
        rep = assemble_and_validate_m311_panels(rec.get("panels", []))
        disp = dispatch_solver_with_integrity_gate(rep, task_type=gt["task_type"], question=gt["question"])
        cred = compute_strict_answer_correctness(report=rep, dispatch_res=disp, gt_answer=gt["answer"], answer_type=gt["answer_type"])
        rows.append({"task_id": gt["id"], "task_type": gt["task_type"], "difficulty": f"d{gt['difficulty']}", "ground_truth": gt["answer"], "solver_prediction": disp["answer"], "structural_valid": rep.structural_valid, "solver_executed": disp["solver_executed"], "is_correct": cred["strict_e2e_correct"], "latency_ms": rec.get("latency_ms"), "validation_errors": rep.errors})
    n, ok_n = len(rows), sum(1 for r in rows if r["is_correct"])
    lats = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    return {"overall": {"total": n, "structural_valid": sum(1 for r in rows if r["structural_valid"]), "solver_executed": sum(1 for r in rows if r["solver_executed"]), "strict_e2e_correct": ok_n, "strict_e2e_accuracy": round(ok_n / n, 4) if n else 0.0, "wilson_95_ci": list(wilson_ci(ok_n, n)), "mean_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0, "median_latency_ms": percentile(lats, 50.0)}, "by_task_type": {tt: {"correct": sum(1 for r in rows if r["task_type"] == tt and r["is_correct"]), "total": sum(1 for r in rows if r["task_type"] == tt)} for tt in TASK_TYPES}, "tasks": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M3.11 neuro-symbolic doorway ROI pipeline.")
    p.add_argument("--dataset", type=Path, default=Path("tasks/confirm_v1"))
    p.add_argument("--out", type=Path, default=DEFAULT_M311_DIR / "confirm_predictions.jsonl")
    p.add_argument("--max-tasks", type=int, default=None)
    args = p.parse_args(argv)
    res = run_m311_dataset_eval(dataset_dir=args.dataset, pred_path=args.out, max_tasks=args.max_tasks)
    print(json.dumps({k: v for k, v in res.items() if k != "tasks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
