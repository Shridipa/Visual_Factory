from __future__ import annotations

import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from factory.dataset import load_tasks
from factory.spec import TASK_TYPES

SYSTEM_INSTRUCTION = (
    "You are evaluating a floor-plan evacuation diagram. Read the diagram, its legend, "
    "room labels, door labels (D#), exits (E#), staircases (S#), blocked doors, and "
    "one-way arrows carefully. Follow the exact output format requested in the question."
)
DEFAULT_SELECTION_SEED = 20261125

_FINAL_INT_RE = re.compile(r"(?:final\s+answer|answer)\s*[:\-]\s*(-?\d+)\b", re.IGNORECASE)
_ANY_INT_RE = re.compile(r"(?<![A-Za-z0-9])(-?\d+)(?![0-9])")
_FINAL_YN_RE = re.compile(r"(?:final\s+answer|answer)\s*[:\-]\s*(yes|no)\b", re.IGNORECASE)
_ANY_YN_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_FINAL_DOOR_RE = re.compile(r"(?:final\s+answer|answer)\s*[:\-]\s*(?:door\s+)?(D\d+)\b", re.IGNORECASE)
_ANY_DOOR_RE = re.compile(r"\b(D\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class BlindedTask:
    id: str
    task_type: str
    difficulty: int
    image_path: Path
    image_sha256: str
    question: str
    answer_type: str


@dataclass(frozen=True)
class ParseResult:
    parsed: int | str | None
    parse_ok: bool
    error: str | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def encode_png_bytes(image: Any) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def norm_room_label(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text.startswith("ROOM "):
        text = text[5:].strip()
    match = re.match(r"^F\d+-([A-Z0-9]+)$", text)
    return match.group(1) if match else text


def build_prompt_text(question: str) -> str:
    return question.strip()


def prompt_sha256(question: str, system_instruction: str = SYSTEM_INSTRUCTION) -> str:
    payload = json.dumps({"system": system_instruction, "question": build_prompt_text(question)}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_blinded_tasks(dataset_dir: str | Path) -> list[BlindedTask]:
    root = Path(dataset_dir)
    return [
        BlindedTask(
            id=str(raw["id"]),
            task_type=str(raw["task_type"]),
            difficulty=int(raw["difficulty"]),
            image_path=root / str(raw["image"]),
            image_sha256=str(raw["image_sha256"]),
            question=str(raw["question"]),
            answer_type=str(raw["answer_type"]),
        )
        for raw in load_jsonl(root / "tasks.jsonl")
    ]


def _match_last(patterns: tuple[re.Pattern[str], ...], cleaned: str, transform: Callable[[str], Any], err: str) -> ParseResult:
    for pat in patterns:
        matches = pat.findall(cleaned)
        if matches:
            return ParseResult(parsed=transform(matches[-1]), parse_ok=True)
    return ParseResult(parsed=None, parse_ok=False, error=err)


def parse_answer(raw_text: str | None, answer_type: str, task_type: str | None = None) -> ParseResult:
    if raw_text is None or not raw_text.strip():
        return ParseResult(parsed=None, parse_ok=False, error="empty_response")
    cleaned = raw_text.replace("`", "").replace("*", "").strip()
    if answer_type == "int":
        if re.fullmatch(r"-?\d+", cleaned):
            return ParseResult(parsed=int(cleaned), parse_ok=True)
        return _match_last((_FINAL_INT_RE, _ANY_INT_RE), cleaned, int, "no_integer_found")
    if answer_type == "str":
        if task_type == "blocked_door":
            return _match_last((_FINAL_YN_RE, _ANY_YN_RE), cleaned, str.capitalize, "no_yes_no_found")
        if task_type == "critical_door":
            return _match_last((_FINAL_DOOR_RE, _ANY_DOOR_RE), cleaned, str.upper, "no_door_label_found")
        door = _match_last((_FINAL_DOOR_RE, _ANY_DOOR_RE), cleaned, str.upper, "no_door_label_found")
        return door if door.parse_ok else _match_last((_FINAL_YN_RE, _ANY_YN_RE), cleaned, str.capitalize, "no_yes_no_found")
    return ParseResult(parsed=None, parse_ok=False, error=f"unsupported_answer_type:{answer_type}")


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p, z2 = successes / total, z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def prf1(tp: int, pred_n: int, gt_n: int) -> dict[str, Any]:
    fp, fn = max(0, pred_n - tp), max(0, gt_n - tp)
    if pred_n == 0 and gt_n == 0:
        p = r = f1 = 1.0
    else:
        p = tp / pred_n if pred_n > 0 else 0.0
        r = tp / gt_n if gt_n > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if p + r > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "pred": pred_n, "gt": gt_n, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100.0 * (len(ordered) - 1))))
    return round(float(ordered[idx]), 2)


def exact_mcnemar_test(a_only_correct: int, b_only_correct: int) -> dict[str, Any]:
    b, c = int(a_only_correct), int(b_only_correct)
    n_disc = b + c
    if n_disc == 0:
        return {"test": "exact_mcnemar_binomial_two_sided", "discordant_pairs": 0, "b_image_only_correct": b, "c_question_only_correct": c, "p_value_exact": 1.0, "p_value_mid_p": 1.0, "significant_alpha_0_05": False, "asymptotic_chi2_applicable": False, "note": "No discordant pairs; conditions agreed on every task."}
    k, denom = min(b, c), 2**n_disc
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / denom
    mid_tail = (sum(math.comb(n_disc, i) for i in range(k)) + 0.5 * math.comb(n_disc, k)) / denom
    p_exact, p_mid = min(1.0, 2.0 * tail), min(1.0, 2.0 * mid_tail)
    return {"test": "exact_mcnemar_binomial_two_sided", "discordant_pairs": n_disc, "b_image_only_correct": b, "c_question_only_correct": c, "p_value_exact": round(p_exact, 6), "p_value_mid_p": round(p_mid, 6), "significant_alpha_0_05": bool(p_exact < 0.05), "asymptotic_chi2_applicable": n_disc >= 25, "note": f"Exact binomial test is used because discordant count n_disc={n_disc} is below the chi-squared rule-of-thumb (>=25)."}


def _gt_class(task_type: str, answer: Any) -> str:
    if task_type == "blocked_door":
        return str(answer)
    if task_type == "one_way_doors":
        return "unreachable (-1)" if answer == -1 else "finite_route"
    if task_type == "critical_door":
        return "label" if isinstance(answer, str) else ("count_0" if answer == 0 else "count_nonzero")
    return str(answer)


def _summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    inf_errors = sum(1 for x in items if x["state"] == "inference_failure")
    not_attempted = sum(1 for x in items if x["state"] == "not_attempted")
    parse_failures = sum(1 for x in items if x["state"] == "parse_failure")
    completed = sum(1 for x in items if x["state"] == "completed")
    evaluated = completed + parse_failures
    correct = sum(1 for x in items if x["is_correct"])
    lats = [float(x["latency_ms"]) for x in items if x.get("latency_ms") is not None]
    mean_lat = round(sum(lats) / len(lats), 2) if lats else 0.0
    p95_lat = round(sorted(lats)[min(len(lats) - 1, math.ceil(0.95 * len(lats)) - 1)], 2) if lats else 0.0
    available = evaluated > 0
    return {
        "status": "inference_unavailable" if not available else ("partial" if not_attempted or inf_errors else "ok"),
        "total": total,
        "evaluated": evaluated,
        "completed": completed,
        "coverage": round(evaluated / total, 4) if total else 0.0,
        "inference_errors": inf_errors,
        "not_attempted": not_attempted,
        "parse_failures": parse_failures if available else 0,
        "parsed": completed,
        "correct": correct,
        "accuracy": round(correct / evaluated, 4) if available else None,
        "accuracy_over_planned": round(correct / total, 4) if available and total else None,
        "accuracy_over_parsed": round(correct / completed, 4) if available and completed else None,
        "wilson_ci_95": list(wilson_ci(correct, evaluated)) if available else None,
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
    }


def _majority_baseline(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"majority_class": None, "correct": 0, "total": 0, "accuracy": 0.0}
    maj_label, maj_count = Counter(str(r["answer"]) for r in records).most_common(1)[0]
    total = len(records)
    return {"majority_class": maj_label, "correct": maj_count, "total": total, "accuracy": round(maj_count / total, 4), "wilson_ci_95": list(wilson_ci(maj_count, total))}


def score_predictions(ground_truth_records: list[dict[str, Any]], prediction_records: list[dict[str, Any]]) -> dict[str, Any]:
    preds_by_id = {str(p["task_id"]): p for p in prediction_records}
    rows: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_class: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    gt_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for gt in ground_truth_records:
        tid, tt, diff_num = str(gt["id"]), gt["task_type"], gt["difficulty"]
        gt_by_type[tt].append(gt)
        pred = preds_by_id.get(tid)
        if pred is None:
            row = {"task_id": tid, "task_type": tt, "difficulty": diff_num, "ground_truth": gt["answer"], "predicted": None, "state": "not_attempted", "parse_ok": False, "inference_error": None, "is_correct": False, "latency_ms": None}
        else:
            inf_err, parse_ok, parsed_val = pred.get("inference_error"), bool(pred.get("parse_ok", False)), pred.get("parsed_answer")
            state = "inference_failure" if inf_err is not None else ("parse_failure" if not parse_ok else "completed")
            row = {"task_id": tid, "task_type": tt, "difficulty": diff_num, "ground_truth": gt["answer"], "predicted": parsed_val, "state": state, "parse_ok": parse_ok, "inference_error": inf_err, "is_correct": state == "completed" and parsed_val == gt["answer"], "latency_ms": pred.get("latency_ms")}
        rows.append(row)
        dkey = f"d{diff_num}"
        by_type[tt].append(row)
        by_diff[dkey].append(row)
        by_cell[f"{tt}/{dkey}"].append(row)
        by_class[tt][_gt_class(tt, gt["answer"])].append(row)
    type_summaries = {tt: {**_summarize_group(rlist), "majority_baseline": _majority_baseline(gt_by_type[tt])} for tt, rlist in sorted(by_type.items())}
    class_summaries = {tt: {b: _summarize_group(rlist) for b, rlist in sorted(bkts.items())} for tt, bkts in sorted(by_class.items())}
    return {"overall": _summarize_group(rows), "by_task_type": type_summaries, "by_difficulty": {k: _summarize_group(v) for k, v in sorted(by_diff.items())}, "by_cell": {k: _summarize_group(v) for k, v in sorted(by_cell.items())}, "by_class": class_summaries, "records": rows}


def select_stratified_18_v2(dataset_dir: str | Path = "tasks/pilot_v2", *, seed: int = DEFAULT_SELECTION_SEED) -> dict[str, Any]:
    ds_path = Path(dataset_dir)
    tasks_path = ds_path / "tasks.jsonl"
    tasks_sha = sha256_file(tasks_path)
    by_cell: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in load_tasks(tasks_path):
        by_cell[str(rec["task_type"]), int(rec["difficulty"])].append(rec)
    rng = random.Random(seed)
    quotas = {"blocked_door": ["No", "Yes", "No"], "one_way_doors": ["finite_route", "unreachable (-1)", "finite_route"], "critical_door": ["count_nonzero", "label", "count_0"]}
    for vals in quotas.values():
        rng.shuffle(vals)
    selections: list[dict[str, Any]] = []
    for tt in TASK_TYPES:
        used: set[Any] = set()
        for d_idx, diff in enumerate((1, 2, 3)):
            candidates = list(by_cell[tt, diff])
            rng.shuffle(candidates)
            target = quotas[tt][d_idx] if tt in quotas else None
            chosen = next((c for c in candidates if (_gt_class(tt, c["answer"]) == target if target else c["answer"] not in used)), None)
            if chosen is None and tt == "critical_door" and target and target.startswith("count"):
                chosen = next((c for c in candidates if isinstance(c["answer"], int)), None)
            chosen = chosen or candidates[0]
            used.add(chosen["answer"])
            selections.append({"task_id": chosen["id"], "task_type": tt, "difficulty": diff, "image": chosen["image"], "image_sha256": chosen["image_sha256"], "ground_truth_answer": chosen["answer"], "ground_truth_class": _gt_class(tt, chosen["answer"]), "selection_rationale": f"quota={target}" if target else "distinct_int"})
    return {"selection_version": "v2", "seed": seed, "dataset_dir": str(ds_path), "tasks_jsonl_sha256": tasks_sha, "task_count": len(selections), "task_ids": [s["task_id"] for s in selections], "selections": selections}
