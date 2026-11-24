"""Question templates and answer formatting.

Every question is generated from the scene specification plus the task query.
Rules enforced here (checked again by gate 4):

* only information visible in the image is referenced (room letters, door
  labels, exit labels, floor titles, arrow legend);
* the answer convention is stated explicitly, so the task has one answer;
* no answer leakage: the ground-truth value is never spelled out.
"""

from __future__ import annotations

import random
from typing import Any

from .spec import SceneSpec

#: At least one of these phrases must appear for the question to be
#: unambiguous about the convention it relies on.
REQUIRED_CONCEPTS: dict[str, list[tuple[str, ...]]] = {
    "shortest_route": [("minimum", "fewest")],
    "blocked_door": [("blocked", "closed", "impassable")],
    "critical_door": [("critical", "cut off", "separate", "unreachable")],
    "reachable_rooms": [("excluding", "exclude")],
    "one_way_doors": [("arrow", "one-way")],
    "multi_floor": [("floor",), ("staircase", "staircases", "connection")],
}

TEMPLATES: dict[str, list[str]] = {
    "shortest_route": [
        "What is the minimum number of doors a person must pass through to travel "
        "from {room} to {exit}? Answer with a single integer.",
        "Starting in {room}, what is the fewest doors that must be passed through to "
        "reach {exit}? Answer with a single integer.",
    ],
    "blocked_door": [
        "If {door} is blocked and cannot be used, can a person starting in {room} "
        "still reach {exit}? Answer Yes or No.",
        "{door} is closed and impassable. Can someone starting in {room} still reach "
        "{exit}? Answer Yes or No.",
    ],
    "critical_door_count": [
        "An interior door is critical if blocking that one door would make {exit} "
        "unreachable from {room}. How many critical interior doors are there in this "
        "floor plan? Answer with a single integer.",
        "Count the interior doors in this floor plan whose closure alone would cut off "
        "{room} from {exit}. Answer with a single integer.",
    ],
    "critical_door_label": [
        "Exactly one interior door in this floor plan is critical: blocking it would "
        "make {exit} unreachable from {room}. Which door is it? Answer with the label "
        "of that door as shown in the image.",
        "Exactly one interior door, if blocked, would separate {room} from {exit}. "
        "Give the label of that door as shown in the image.",
    ],
    "reachable_rooms": [
        "How many rooms can a person reach from {room} within {n} door transitions? "
        "Count every room reachable in {n} or fewer transitions, excluding the room "
        "the person starts in. Answer with a single integer.",
        "Starting in {room}, how many other rooms lie within {n} door transitions? "
        "Count rooms reachable in {n} or fewer transitions and exclude the starting "
        "room. Answer with a single integer.",
    ],
    "one_way_doors": [
        "Arrows mark one-way doors: a person may pass through them only in the "
        "direction the arrow points. What is the minimum number of doors a person must "
        "pass through to travel from {room} to {exit}? Answer with a single integer, "
        "or -1 if it is impossible.",
        "Some doors are one-way, marked with arrows that show the only allowed "
        "direction. Starting in {room}, what is the fewest doors needed to reach "
        "{exit}? Answer with a single integer, or -1 if no valid route exists.",
    ],
    "multi_floor": [
        "A person is in {room} on {start_floor}. Counting every door and every "
        "staircase as one connection, what is the minimum number of connections needed "
        "to reach {exit}? Answer with a single integer.",
        "{room} is on {start_floor}. Treating each door and each staircase as one "
        "connection, what is the fewest connections needed to reach {exit}? Answer "
        "with a single integer.",
    ],
}


class AnswerFormatError(ValueError):
    """The solver output cannot be turned into an unambiguous answer."""


def room_name(spec: SceneSpec, room_id: str) -> str:
    return f"Room {spec.label_of(room_id)}"


def exit_name(label: str) -> str:
    return f"Exit {label}"


def door_name(door_id: str) -> str:
    return f"Door {door_id}"


def render_question(
    task_type: str,
    spec: SceneSpec,
    query: dict[str, Any],
    rng: random.Random,
) -> str:
    """Render one question for a task, choosing a wording template at random."""

    fields: dict[str, Any] = {"room": room_name(spec, query["start_room"])}
    if "exit_label" in query:
        fields["exit"] = exit_name(query["exit_label"])
    if "door_id" in query:
        fields["door"] = door_name(query["door_id"])
    if "max_transitions" in query:
        fields["n"] = query["max_transitions"]
    if task_type == "multi_floor":
        fields["start_floor"] = spec.floors_map[spec.room(query["start_room"]).floor].label

    key = task_type
    if task_type == "critical_door":
        key = f"critical_door_{query.get('mode', 'count')}"

    template = rng.choice(TEMPLATES[key])
    return template.format(**fields)


def format_answer(task_type: str, value: Any, query: dict[str, Any]) -> Any:
    """Convert a raw solver value into the published ground-truth answer."""

    if task_type in {"shortest_route", "reachable_rooms", "one_way_doors", "multi_floor"}:
        if not isinstance(value, int):
            raise AnswerFormatError(f"{task_type}: expected int, got {type(value).__name__}")
        return value
    if task_type == "blocked_door":
        if value not in {"Yes", "No"}:
            raise AnswerFormatError(f"blocked_door: unexpected value {value!r}")
        return value
    if task_type == "critical_door":
        doors = list(value)
        if query.get("mode", "count") == "count":
            return len(doors)
        if len(doors) != 1:
            raise AnswerFormatError(
                f"critical_door/label requires exactly one answer, solvers found {len(doors)}"
            )
        return doors[0]
    raise AnswerFormatError(f"unknown task type {task_type}")


def answer_type_for(task_type: str, query: dict[str, Any]) -> str:
    """Machine-readable answer type used for exact-match scoring."""

    if task_type == "blocked_door":
        return "str"
    if task_type == "critical_door" and query.get("mode", "count") == "label":
        return "str"
    return "int"


def expected_semantics(task_type: str, query: dict[str, Any]) -> str:
    """Human-readable statement of the convention, stored in the record."""

    if task_type == "shortest_route":
        return "number of door transitions from the start room to the named exit; -1 if unreachable"
    if task_type == "blocked_door":
        return "Yes if the named exit is still reachable after the door is closed, else No"
    if task_type == "critical_door":
        if query.get("mode", "count") == "label":
            return "label of the unique interior door whose closure disconnects start from exit"
        return "number of interior doors whose single closure disconnects start from exit"
    if task_type == "reachable_rooms":
        return "count of rooms with shortest door-distance <= N, excluding the start room"
    if task_type == "one_way_doors":
        return "minimum door transitions respecting one-way arrows; -1 if unreachable"
    if task_type == "multi_floor":
        return "minimum connections (doors and staircases each count once) across floors"
    return ""
