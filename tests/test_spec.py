"""Scene-specification contract and query validation."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from factory.spec import SceneSpec, query_problems


def _validate(data: dict[str, Any]) -> SceneSpec:
    return SceneSpec.model_validate(data)


def test_base_scene_is_valid(base_scene_dict: dict[str, Any]) -> None:
    spec = _validate(base_scene_dict)
    assert spec.entry_room == "A"
    assert spec.exit_labels == ["E1"]
    assert len(spec.rooms) == 2


def test_duplicate_room_labels_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["label"] = "A"
    with pytest.raises(ValidationError, match="duplicate room labels"):
        _validate(data)


def test_door_referencing_unknown_room_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["a_room"] = "Z"
    with pytest.raises(ValidationError, match="unknown room"):
        _validate(data)


def test_door_anchor_off_the_shared_wall_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["anchor"] = [8.0, 12.0]  # wall segment is y in 0..9
    with pytest.raises(ValidationError, match="not on the shared wall"):
        _validate(data)


def test_exit_off_the_outer_wall_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["anchor"] = [12.0, 4.5]
    with pytest.raises(ValidationError, match="not on an outer wall"):
        _validate(data)


def test_overlapping_rooms_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["x0"] = 7
    with pytest.raises(ValidationError, match="overlap"):
        _validate(data)


def test_door_connecting_a_room_to_itself_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["b_room"] = "A"
    with pytest.raises(ValidationError, match="to itself"):
        _validate(data)


def test_duplicate_door_ids_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["id"] = "D1"
    with pytest.raises(ValidationError, match="duplicate door ids"):
        _validate(data)


def test_scene_without_exit_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"] = [data["doors"][0]]
    with pytest.raises(ValidationError, match="no emergency exit"):
        _validate(data)


def test_internal_door_cannot_carry_a_second_anchor(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["b_anchor"] = [1.0, 1.0]
    with pytest.raises(ValidationError, match="must not carry b_anchor"):
        _validate(data)


def test_exit_door_cannot_have_a_target_room(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["b_room"] = "A"
    with pytest.raises(ValidationError, match="must not have a b_room"):
        _validate(data)


def test_room_outside_the_grid_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["x1"] = 40.0
    with pytest.raises(ValidationError, match="exceeds grid"):
        _validate(data)


def test_staircase_must_join_adjacent_floors(multi_floor_spec) -> None:
    data = multi_floor_spec.model_dump(mode="json")
    stair = next(door for door in data["doors"] if door["kind"] == "stair")
    stair["b_room"] = "B"  # floor 0, so the link does not cross a floor
    with pytest.raises(ValidationError, match="adjacent floors"):
        _validate(data)


# --------------------------------------------------------------------------
# Query contract
# --------------------------------------------------------------------------
def test_query_names_unknown_start_room(cycle_spec) -> None:
    problems = query_problems(
        cycle_spec, "shortest_route", {"start_room": "Z", "exit_label": "E1"}
    )
    assert any("unknown start room" in problem for problem in problems)


def test_query_start_must_match_the_scene_entry(cycle_spec) -> None:
    problems = query_problems(
        cycle_spec, "shortest_route", {"start_room": "B", "exit_label": "E1"}
    )
    assert any("differs from the scene entry room" in problem for problem in problems)


def test_query_names_unknown_exit(cycle_spec) -> None:
    problems = query_problems(
        cycle_spec, "shortest_route", {"start_room": "A", "exit_label": "E9"}
    )
    assert any("unknown exit" in problem for problem in problems)


def test_hypothetical_closure_must_target_an_interior_door(cycle_spec) -> None:
    problems = query_problems(
        cycle_spec,
        "blocked_door",
        {"start_room": "A", "exit_label": "E1", "door_id": "E1"},
    )
    assert any("interior door" in problem for problem in problems)


def test_hypothetical_closure_must_target_an_open_door(cycle_spec) -> None:
    doors = [
        door.model_copy(update={"state": "blocked"}) if door.id == "D2" else door
        for door in cycle_spec.doors
    ]
    spec = cycle_spec.model_copy(update={"doors": doors})
    problems = query_problems(
        spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D2"}
    )
    assert any("currently open door" in problem for problem in problems)


def test_reachable_budget_above_room_count_rejected(chain_spec) -> None:
    problems = query_problems(
        chain_spec, "reachable_rooms", {"start_room": "A", "max_transitions": 99}
    )
    assert any("max_transitions" in problem for problem in problems)


def test_malformed_query_reported_not_raised(cycle_spec) -> None:
    problems = query_problems(cycle_spec, "shortest_route", {"start_room": "A"})
    assert any(problem.startswith("invalid query") for problem in problems)
