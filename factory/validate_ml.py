from __future__ import annotations

import io
import re
from typing import Any

from PIL import Image
from pydantic import ValidationError

from .render import (
    check_label_fit,
    legend_entries,
    required_legend_keys,
    room_label_style,
    verify_rendered_evidence,
)
from .spec import (
    GENERATOR_VERSION,
    SPEC_VERSION,
    SceneSpec,
    distractor_namespace_problems,
    parse_query,
    query_problems,
    scene_problems,
)
from .templates import REQUIRED_CONCEPTS

GATE_TITLES: dict[int, str] = {1: "schema_and_contract", 2: "solver_agreement", 3: "task_quality", 4: "unambiguity_and_readability", 5: "integrity"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])-?\d+(?![0-9])")


def check_answer_leakage(spec: SceneSpec, task_type: str, question: str, answer: Any, query: dict[str, Any]) -> str | None:
    allowed: set[int] = {-1}
    if "max_transitions" in query:
        allowed.add(int(query["max_transitions"]))
    start = query.get("start_room")
    if start in spec.rooms_map:
        allowed.add(spec.room(start).floor)
    if isinstance(answer, int):
        if answer not in allowed and answer in (int(m.group()) for m in _NUMBER.finditer(question)):
            return f"question contains the answer value {answer}"
        return None
    if isinstance(answer, str) and task_type != "blocked_door" and re.search(rf"(?<![A-Za-z0-9]){re.escape(answer)}(?![A-Za-z0-9])", question):
        return f"question contains the answer text {answer!r}"
    return None


def check_required_concepts(task_type: str, question: str) -> list[str]:
    lowered = question.lower()
    return ["question omits convention: " + " / ".join(alts) for alts in REQUIRED_CONCEPTS.get(task_type, []) if not any(w in lowered for w in alts)]


def check_referents(spec: SceneSpec, task_type: str, question: str, query: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    start = query.get("start_room")
    if start in spec.rooms_map and f"Room {spec.label_of(start)}" not in question:
        problems.append("question does not name the start room label")
    if (exit_label := query.get("exit_label")) and f"Exit {exit_label}" not in question:
        problems.append("question does not name the exit label")
    if (door_id := query.get("door_id")) and f"Door {door_id}" not in question:
        problems.append("question does not name the door label")
    return problems


def _answer_range_problem(spec: SceneSpec, task_type: str, answer: Any, query: dict[str, Any]) -> str | None:
    if task_type in {"shortest_route", "one_way_doors", "multi_floor"}:
        return f"unexpected route answer {answer!r}" if not isinstance(answer, int) or answer < -1 else None
    if task_type == "reachable_rooms":
        if not isinstance(answer, int) or not 0 <= answer < len(spec.rooms):
            return f"reachable-room count {answer!r} outside 0..{len(spec.rooms) - 1}"
        if answer > int(query.get("max_transitions", 0)) * 4 + 1:
            return "reachable-room count implausible for the transition budget"
        return None
    if task_type == "critical_door":
        if query.get("mode", "count") == "count":
            return f"critical-door count {answer!r} is invalid" if not isinstance(answer, int) or answer < 0 else None
        return f"critical-door label answer {answer!r} is not a string" if not isinstance(answer, str) else None
    if task_type == "blocked_door" and answer not in {"Yes", "No"}:
        return f"blocked-door answer {answer!r} is not Yes/No"
    return None


def validate_task(
    *,
    spec: SceneSpec,
    task_type: str,
    query: dict[str, Any],
    question: str,
    primary: Any,
    alternative: Any,
    answer: Any,
    answer_type: str,
    image_sha256: str | None = None,
    image_bytes: bytes | None = None,
    force_review: bool = False,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    review_reasons: list[str] = []

    def add(gate: int, name: str, passed: bool, detail: str = "") -> None:
        checks.append({"gate": gate, "name": name, "passed": bool(passed), "detail": detail})

    add(1, "scene_spec_valid", not (structural := scene_problems(spec)), "; ".join(structural[:6]))
    add(1, "query_contract_valid", not (semantic := query_problems(spec, task_type, query)), "; ".join(semantic[:6]))
    parse_error = ""
    try:
        parse_query(task_type, query)
    except (ValidationError, KeyError, TypeError) as exc:
        parse_error = str(exc)
    add(1, "query_parses", not parse_error, parse_error)
    add(1, "question_present", bool(question.strip()))

    agree = primary == alternative and type(primary) is type(alternative)
    add(2, "independent_solvers_agree", agree, "" if agree else f"primary={primary!r} alternative={alternative!r}")
    if task_type == "critical_door" and query.get("mode", "count") == "label":
        add(4, "unique_critical_door", isinstance(primary, list) and len(primary) == 1, f"found {primary!r}")

    leakage = check_answer_leakage(spec, task_type, question, answer, query)
    add(3, "no_answer_leakage", leakage is None, leakage or "")
    range_problem = _answer_range_problem(spec, task_type, answer, query)
    add(3, "answer_consistent", range_problem is None, range_problem or "")
    referents = check_referents(spec, task_type, question, query)
    add(3, "referents_visible", not referents, "; ".join(referents))
    ns_problems = distractor_namespace_problems(spec)
    add(3, "distractor_namespace_clean", not ns_problems, "; ".join(ns_problems[:6]))
    expected_type = "int" if answer_type == "int" else "str"
    actual_type = "int" if isinstance(answer, int) and not isinstance(answer, bool) else "str"
    add(3, "answer_type_matches", expected_type == actual_type, f"declared {answer_type}, got {actual_type}")

    concepts = check_required_concepts(task_type, question)
    add(4, "convention_stated", not concepts, "; ".join(concepts))
    readability = check_label_fit(spec)
    add(4, "labels_legible", not readability, "; ".join(readability[:6]))
    missing = sorted(required_legend_keys(spec) - {k for k, _t in legend_entries(spec)})
    add(4, "legend_sufficient", not missing, f"missing symbols: {missing}" if missing else "")

    if image_bytes is not None:
        try:
            with Image.open(io.BytesIO(image_bytes)) as raw_img:
                ev = verify_rendered_evidence(spec, raw_img.convert("RGB"), task_type=task_type, query=query)
            add(4, "rendered_evidence_verified", bool(ev["passed"]), "; ".join(ev["issues"][:6]))
            if ev.get("requires_human_review") or not ev.get("pixel_proof_reliable", False):
                review_reasons.extend(ev.get("review_reasons") or ["pixel_proof_unreliable"])
        except (OSError, ValueError, KeyError, SyntaxError, EOFError) as exc:
            add(4, "rendered_evidence_verified", False, f"corrupt_png:{exc}")
    else:
        add(4, "rendered_evidence_verified", True, "skipped: no image_bytes supplied")
        review_reasons.append("pixel_evidence_not_supplied")

    hash_ok = bool(image_sha256) and bool(_HEX64.match(image_sha256 or ""))
    add(5, "image_hash_present", hash_ok, "" if hash_ok else "missing or malformed SHA-256")
    add(5, "versions_recorded", spec.spec_version == SPEC_VERSION and spec.generator_version == GENERATOR_VERSION, f"spec={spec.spec_version} generator={spec.generator_version}")
    add(5, "knobs_recorded", bool(spec.knobs.get("task_type")) and bool(spec.knobs.get("difficulty")))

    failed_gates = sorted({c["gate"] for c in checks if not c["passed"]})
    tight = [r.label for r in spec.rooms if (st := room_label_style(r)) is not None and st[0] <= 10]
    if tight:
        review_reasons.append("tight labels: " + ", ".join(tight))
    if force_review:
        review_reasons.append("sampled for human spot-check")

    return {
        "gates_passed": [g for g in sorted(GATE_TITLES) if g not in failed_gates],
        "gates_failed": failed_gates,
        "gates": [{"gate": g, "name": GATE_TITLES[g], "passed": g not in failed_gates} for g in sorted(GATE_TITLES)],
        "checks": checks,
        "passed": not failed_gates,
        "review_required": bool(review_reasons),
        "reviewer_notes": "; ".join(review_reasons),
        "primary_answer": primary,
        "alternative_answer": alternative,
        "answer": answer,
        "answer_type": answer_type,
    }
