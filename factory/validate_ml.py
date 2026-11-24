"""ML validation gates.

Gate 1 - schema and contract: specification, geometry and query are valid.
Gate 2 - solver agreement: primary and alternative solvers return the same value.
Gate 3 - task quality: no answer leakage, answer type/range sanity, referents exist.
Gate 4 - unambiguity and readability: one answer, stated convention, every label
         legible, legend sufficient for every symbol used.
Gate 5 - integrity: image hash present and well formed, versions recorded.

Checks that need human judgement (is the plan *comfortable* to read?) are
surfaced through ``review_required`` instead of being claimed as automated
passes.
"""

from __future__ import annotations

import re
from typing import Any

from .render import (
    check_label_fit,
    legend_entries,
    required_legend_keys,
    room_label_style,
)
from .spec import (
    GENERATOR_VERSION,
    SPEC_VERSION,
    SceneSpec,
    parse_query,
    query_problems,
    scene_problems,
)
from .templates import REQUIRED_CONCEPTS

GATE_TITLES: dict[int, str] = {
    1: "schema_and_contract",
    2: "solver_agreement",
    3: "task_quality",
    4: "unambiguity_and_readability",
    5: "integrity",
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])-?\d+(?![0-9])")


def _number_tokens(text: str) -> list[int]:
    return [int(match.group()) for match in _NUMBER.finditer(text)]


def check_answer_leakage(
    spec: SceneSpec, task_type: str, question: str, answer: Any, query: dict[str, Any]
) -> str | None:
    """Detect the ground-truth value (or a giveaway) inside the question.

    Numbers that the question must contain by construction - the transition
    budget ``N``, the starting floor, and the ``-1`` sentinel - are whitelisted.
    """

    allowed: set[int] = {-1}
    if "max_transitions" in query:
        allowed.add(int(query["max_transitions"]))
    start = query.get("start_room")
    if start in spec.rooms_map:
        allowed.add(spec.room(start).floor)

    if isinstance(answer, int):
        if answer in allowed:
            return None
        if answer in _number_tokens(question):
            return f"question contains the answer value {answer}"
        return None

    if isinstance(answer, str) and task_type != "blocked_door":
        # Yes/No questions always mention both words as answer instructions.
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(answer)}(?![A-Za-z0-9])", question):
            return f"question contains the answer text {answer!r}"
    return None


def check_required_concepts(task_type: str, question: str) -> list[str]:
    lowered = question.lower()
    problems: list[str] = []
    for alternatives in REQUIRED_CONCEPTS.get(task_type, []):
        if not any(word in lowered for word in alternatives):
            problems.append("question omits convention: " + " / ".join(alternatives))
    return problems


def check_referents(spec: SceneSpec, task_type: str, question: str, query: dict[str, Any]) -> list[str]:
    """Every entity the question names must be visible in the rendered scene."""

    problems: list[str] = []
    start = query.get("start_room")
    if start in spec.rooms_map and f"Room {spec.label_of(start)}" not in question:
        problems.append("question does not name the start room label")
    exit_label = query.get("exit_label")
    if exit_label and f"Exit {exit_label}" not in question:
        problems.append("question does not name the exit label")
    door_id = query.get("door_id")
    if door_id and f"Door {door_id}" not in question:
        problems.append("question does not name the door label")
    return problems


def _answer_range_problem(spec: SceneSpec, task_type: str, answer: Any, query: dict[str, Any]) -> str | None:
    if task_type in {"shortest_route", "one_way_doors", "multi_floor"}:
        if not isinstance(answer, int) or answer < -1:
            return f"unexpected route answer {answer!r}"
        if answer < -1:
            return "route answer below the -1 sentinel"
        return None
    if task_type == "reachable_rooms":
        if not isinstance(answer, int) or not 0 <= answer < len(spec.rooms):
            return f"reachable-room count {answer!r} outside 0..{len(spec.rooms) - 1}"
        if answer > int(query.get("max_transitions", 0)) * 4 + 1:
            # A very large count for a tiny budget usually signals a broken graph.
            return "reachable-room count implausible for the transition budget"
        return None
    if task_type == "critical_door":
        if query.get("mode", "count") == "count":
            if not isinstance(answer, int) or answer < 0:
                return f"critical-door count {answer!r} is invalid"
            return None
        if not isinstance(answer, str):
            return f"critical-door label answer {answer!r} is not a string"
        return None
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
    force_review: bool = False,
) -> dict[str, Any]:
    """Run every gate for one task and return a machine-readable report."""

    checks: list[dict[str, Any]] = []

    def add(gate: int, name: str, passed: bool, detail: str = "") -> None:
        checks.append({"gate": gate, "name": name, "passed": bool(passed), "detail": detail})

    # -- gate 1: schema and contract ---------------------------------------
    structural = scene_problems(spec)
    add(1, "scene_spec_valid", not structural, "; ".join(structural[:6]))
    semantic = query_problems(spec, task_type, query)
    add(1, "query_contract_valid", not semantic, "; ".join(semantic[:6]))
    parse_error = ""
    try:
        parse_query(task_type, query)
    except Exception as exc:  # noqa: BLE001 - report any parse failure verbatim
        parse_error = str(exc)
    add(1, "query_parses", not parse_error, parse_error)
    add(1, "question_present", bool(question.strip()))

    # -- gate 2: solver agreement ------------------------------------------
    agree = primary == alternative and type(primary) is type(alternative)
    add(
        2,
        "independent_solvers_agree",
        agree,
        "" if agree else f"primary={primary!r} alternative={alternative!r}",
    )
    if task_type == "critical_door" and query.get("mode", "count") == "label":
        unique = isinstance(primary, list) and len(primary) == 1
        add(4, "unique_critical_door", unique, f"found {primary!r}")

    # -- gate 3: task quality ----------------------------------------------
    leakage = check_answer_leakage(spec, task_type, question, answer, query)
    add(3, "no_answer_leakage", leakage is None, leakage or "")
    range_problem = _answer_range_problem(spec, task_type, answer, query)
    add(3, "answer_consistent", range_problem is None, range_problem or "")
    referents = check_referents(spec, task_type, question, query)
    add(3, "referents_visible", not referents, "; ".join(referents))
    expected_type = "int" if answer_type == "int" else "str"
    actual_type = "int" if isinstance(answer, int) and not isinstance(answer, bool) else "str"
    add(3, "answer_type_matches", expected_type == actual_type, f"declared {answer_type}, got {actual_type}")

    # -- gate 4: unambiguity and readability -------------------------------
    concepts = check_required_concepts(task_type, question)
    add(4, "convention_stated", not concepts, "; ".join(concepts))
    readability = check_label_fit(spec)
    add(4, "labels_legible", not readability, "; ".join(readability[:6]))
    required = required_legend_keys(spec)
    present = {kind for kind, _text in legend_entries(spec)}
    missing = sorted(required - present)
    add(4, "legend_sufficient", not missing, f"missing symbols: {missing}" if missing else "")

    # -- gate 5: integrity --------------------------------------------------
    hash_ok = bool(image_sha256) and bool(_HEX64.match(image_sha256 or ""))
    add(5, "image_hash_present", hash_ok, "" if hash_ok else "missing or malformed SHA-256")
    add(
        5,
        "versions_recorded",
        spec.spec_version == SPEC_VERSION and spec.generator_version == GENERATOR_VERSION,
        f"spec={spec.spec_version} generator={spec.generator_version}",
    )
    add(5, "knobs_recorded", bool(spec.knobs.get("task_type")) and bool(spec.knobs.get("difficulty")))

    failed_gates = sorted(
        {check["gate"] for check in checks if not check["passed"]}
    )
    gates_passed = [gate for gate in sorted(GATE_TITLES) if gate not in failed_gates]

    review_reasons: list[str] = []
    tight = [
        room.label
        for room in spec.rooms
        if (style := room_label_style(room)) is not None and style[0] <= 10
    ]
    if tight:
        review_reasons.append("tight labels: " + ", ".join(tight))
    if force_review:
        review_reasons.append("sampled for human spot-check")

    return {
        "gates_passed": gates_passed,
        "gates_failed": failed_gates,
        "gates": [
            {"gate": gate, "name": GATE_TITLES[gate], "passed": gate not in failed_gates}
            for gate in sorted(GATE_TITLES)
        ],
        "checks": checks,
        "passed": not failed_gates,
        "review_required": bool(review_reasons),
        "reviewer_notes": "; ".join(review_reasons),
        "primary_answer": primary,
        "alternative_answer": alternative,
        "answer": answer,
        "answer_type": answer_type,
    }
