from __future__ import annotations

import copy
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from factory.dataset import (
    build_task,
    check_determinism,
    generate_dataset,
    load_tasks,
    verify_dataset,
)
from factory.difficulty import DEFAULT_DIFFICULTY, load_difficulty_config, resolve_knobs
from factory.generators import GENERATORS
from factory.render import (
    check_label_fit,
    legend_entries,
    render_png_bytes,
    required_legend_keys,
    room_label_style,
)
from factory.solvers import critical_doors, reachable_within, shortest_transitions
from factory.solvers import solve as primary_solve
from factory.solvers_alt import critical_doors as alt_critical_doors
from factory.solvers_alt import solve as alternative_solve
from factory.spec import (
    TASK_TYPES,
    Door,
    FloorPlan,
    Room,
    SceneSpec,
    query_problems,
    scene_problems,
)
from factory.templates import REQUIRED_CONCEPTS

GRID_WIDTH = 24
GRID_HEIGHT = 18
CONFIG = load_difficulty_config()


def _floor(index: int = 0, width: int = GRID_WIDTH, height: int = GRID_HEIGHT) -> FloorPlan:
    return FloorPlan(index=index, label=f"Floor {index}", grid_width=width, grid_height=height)


def _room(room_id: str, label: str, x0: float, y0: float, x1: float, y1: float, floor_index: int = 0) -> Room:
    return Room(id=room_id, label=label, floor=floor_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _internal(door_id: str, a: str, b: str, anchor: tuple[float, float], floor_index: int = 0, **kwargs: Any) -> Door:
    return Door(id=door_id, floor=floor_index, kind="internal", a_room=a, b_room=b, anchor=anchor, **kwargs)


def _exit_door(door_id: str, room_id: str, anchor: tuple[float, float], label: str = "E1", floor_index: int = 0) -> Door:
    return Door(id=door_id, floor=floor_index, kind="exit", a_room=room_id, exit_label=label, anchor=anchor)


def _stair(door_id: str, lower: str, upper: str, anchor: tuple[float, float], b_anchor: tuple[float, float], floor_index: int = 0) -> Door:
    return Door(id=door_id, floor=floor_index, kind="stair", a_room=lower, b_room=upper, anchor=anchor, b_anchor=b_anchor)


def _scene(
    rooms: Iterable[Room],
    doors: Iterable[Door],
    entry: str,
    *,
    floors: Iterable[FloorPlan] | None = None,
    task_type: str = "shortest_route",
    difficulty: int = 1,
    knobs: dict[str, Any] | None = None,
) -> SceneSpec:
    return SceneSpec(
        scene_id="fixture-scene",
        task_type=cast(Any, task_type),
        seed=11,
        difficulty=difficulty,
        floors=list(floors) if floors is not None else [_floor()],
        rooms=list(rooms),
        doors=list(doors),
        entry_room=entry,
        knobs=knobs or {"task_type": task_type, "difficulty": difficulty},
    )


@pytest.fixture()
def cycle_spec() -> SceneSpec:
    rooms = [_room("A", "A", 0, 0, 8, 9), _room("B", "B", 8, 0, 16, 9), _room("C", "C", 0, 9, 8, 18), _room("D", "D", 8, 9, 16, 18)]
    doors = [_internal("D1", "A", "B", (8.0, 4.5)), _internal("D2", "A", "C", (4.0, 9.0)), _internal("D3", "B", "D", (12.0, 9.0)), _internal("D4", "C", "D", (8.0, 13.5)), _exit_door("E1", "D", (12.0, 18.0))]
    return _scene(rooms, doors, "A")


@pytest.fixture()
def chain_spec() -> SceneSpec:
    rooms = [_room("A", "A", 0, 0, 8, 9), _room("B", "B", 8, 0, 16, 9), _room("C", "C", 16, 0, 24, 9), _room("D", "D", 8, 9, 24, 18)]
    doors = [_internal("D1", "A", "B", (8.0, 4.5)), _internal("D2", "B", "C", (16.0, 4.5)), _internal("D3", "B", "D", (12.0, 9.0)), _internal("D4", "C", "D", (20.0, 9.0)), _exit_door("E1", "D", (16.0, 18.0))]
    return _scene(rooms, doors, "A")


@pytest.fixture()
def multi_floor_spec() -> SceneSpec:
    rooms = [_room("A", "A", 0, 0, 10, 18, 0), _room("B", "B", 10, 0, 24, 18, 0), _room("C", "C", 0, 0, 10, 18, 1), _room("D", "D", 10, 0, 24, 18, 1)]
    doors = [_internal("D1", "A", "B", (10.0, 9.0), 0), _stair("D2", "A", "C", (9.0, 17.0), (9.0, 17.0), 0), _internal("D3", "C", "D", (10.0, 9.0), 1), _exit_door("E1", "D", (17.0, 18.0), "E1", 1)]
    return _scene(rooms, doors, "A", floors=[_floor(0), _floor(1)], task_type="multi_floor")


@pytest.fixture()
def directed_spec() -> SceneSpec:
    rooms = [_room("A", "A", 0, 0, 12, 18), _room("B", "B", 12, 0, 24, 18)]
    doors = [_internal("D1", "A", "B", (12.0, 9.0), direction="a_to_b"), _exit_door("E1", "A", (6.0, 18.0))]
    return _scene(rooms, doors, "A", task_type="one_way_doors")


@pytest.fixture()
def base_scene_dict() -> dict[str, Any]:
    rooms = [_room("A", "A", 0, 0, 8, 9), _room("B", "B", 8, 0, 16, 9)]
    doors = [_internal("D1", "A", "B", (8.0, 4.5)), _exit_door("E1", "B", (12.0, 0.0))]
    return _scene(rooms, doors, "A").model_dump(mode="json")


@pytest.fixture()
def copy_dict():
    def _copy(data: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(data)

    return _copy


def test_base_scene_is_valid(base_scene_dict: dict[str, Any]) -> None:
    spec = SceneSpec.model_validate(base_scene_dict)
    assert spec.entry_room == "A"
    assert spec.exit_labels == ["E1"]
    assert len(spec.rooms) == 2


def test_duplicate_room_labels_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["label"] = "A"
    with pytest.raises(ValidationError, match="duplicate room labels"):
        SceneSpec.model_validate(data)


def test_door_referencing_unknown_room_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["a_room"] = "Z"
    with pytest.raises(ValidationError, match="unknown room"):
        SceneSpec.model_validate(data)


def test_door_anchor_off_the_shared_wall_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["anchor"] = [8.0, 12.0]
    with pytest.raises(ValidationError, match="not on the shared wall"):
        SceneSpec.model_validate(data)


def test_exit_off_the_outer_wall_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["anchor"] = [12.0, 4.5]
    with pytest.raises(ValidationError, match="not on an outer wall"):
        SceneSpec.model_validate(data)


def test_overlapping_rooms_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["x0"] = 7
    with pytest.raises(ValidationError, match="overlap"):
        SceneSpec.model_validate(data)


def test_door_connecting_a_room_to_itself_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["b_room"] = "A"
    with pytest.raises(ValidationError, match="to itself"):
        SceneSpec.model_validate(data)


def test_duplicate_door_ids_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["id"] = "D1"
    with pytest.raises(ValidationError, match="duplicate door ids"):
        SceneSpec.model_validate(data)


def test_scene_without_exit_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"] = [data["doors"][0]]
    with pytest.raises(ValidationError, match="no emergency exit"):
        SceneSpec.model_validate(data)


def test_internal_door_cannot_carry_a_second_anchor(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][0]["b_anchor"] = [1.0, 1.0]
    with pytest.raises(ValidationError, match="must not carry b_anchor"):
        SceneSpec.model_validate(data)


def test_exit_door_cannot_have_a_target_room(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["doors"][1]["b_room"] = "A"
    with pytest.raises(ValidationError, match="must not have a b_room"):
        SceneSpec.model_validate(data)


def test_room_outside_the_grid_rejected(base_scene_dict, copy_dict) -> None:
    data = copy_dict(base_scene_dict)
    data["rooms"][1]["x1"] = 40.0
    with pytest.raises(ValidationError, match="exceeds grid"):
        SceneSpec.model_validate(data)


def test_staircase_must_join_adjacent_floors(multi_floor_spec) -> None:
    data = multi_floor_spec.model_dump(mode="json")
    stair = next(door for door in data["doors"] if door["kind"] == "stair")
    stair["b_room"] = "B"
    with pytest.raises(ValidationError, match="adjacent floors"):
        SceneSpec.model_validate(data)


def test_query_names_unknown_start_room(cycle_spec) -> None:
    assert any("unknown start room" in p for p in query_problems(cycle_spec, "shortest_route", {"start_room": "Z", "exit_label": "E1"}))


def test_query_start_must_match_the_scene_entry(cycle_spec) -> None:
    assert any("differs from the scene entry room" in p for p in query_problems(cycle_spec, "shortest_route", {"start_room": "B", "exit_label": "E1"}))


def test_query_names_unknown_exit(cycle_spec) -> None:
    assert any("unknown exit" in p for p in query_problems(cycle_spec, "shortest_route", {"start_room": "A", "exit_label": "E9"}))


def test_hypothetical_closure_must_target_an_interior_door(cycle_spec) -> None:
    assert any("interior door" in p for p in query_problems(cycle_spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "E1"}))


def test_hypothetical_closure_must_target_an_open_door(cycle_spec) -> None:
    doors = [door.model_copy(update={"state": "blocked"}) if door.id == "D2" else door for door in cycle_spec.doors]
    spec = cycle_spec.model_copy(update={"doors": doors})
    assert any("currently open door" in p for p in query_problems(spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D2"}))


def test_reachable_budget_above_room_count_rejected(chain_spec) -> None:
    assert any("max_transitions" in p for p in query_problems(chain_spec, "reachable_rooms", {"start_room": "A", "max_transitions": 99}))


def test_malformed_query_reported_not_raised(cycle_spec) -> None:
    assert any(p.startswith("invalid query") for p in query_problems(cycle_spec, "shortest_route", {"start_room": "A"}))


def test_shortest_route_counts_the_exit_door(cycle_spec) -> None:
    assert shortest_transitions(cycle_spec, "A", "E1") == 3


def test_unreachable_exit_returns_minus_one(directed_spec) -> None:
    assert shortest_transitions(directed_spec, "B", "E1") == -1


def test_one_way_door_is_honoured_in_the_permitted_direction(directed_spec) -> None:
    assert shortest_transitions(directed_spec, "A", "E1") == 1


def test_one_way_door_can_be_closed_between_solvers(directed_spec) -> None:
    assert primary_solve(directed_spec, "one_way_doors", {"start_room": "A", "exit_label": "E1"}) == alternative_solve(directed_spec, "one_way_doors", {"start_room": "A", "exit_label": "E1"})


def test_multiple_routes_do_not_inflate_the_answer(cycle_spec) -> None:
    assert shortest_transitions(cycle_spec, "A", "E1") == 3
    assert shortest_transitions(cycle_spec, "B", "E1") == 2


def test_critical_door_is_the_only_door_of_a_dead_end_room(chain_spec) -> None:
    assert critical_doors(chain_spec, "A", "E1") == ["D1"]


def test_no_critical_door_in_a_redundant_layout(cycle_spec) -> None:
    assert critical_doors(cycle_spec, "A", "E1") == []


def test_extra_blocked_door_can_sever_the_exit(chain_spec) -> None:
    assert shortest_transitions(chain_spec, "A", "E1", frozenset({"D1"})) == -1
    assert shortest_transitions(chain_spec, "A", "E1", frozenset({"D2"})) == 3


def test_reachable_within_excludes_the_start_room(cycle_spec) -> None:
    assert reachable_within(cycle_spec, "A", 1) == 2
    assert reachable_within(cycle_spec, "A", 0) == 0
    assert reachable_within(cycle_spec, "A", 2) == 3


def test_reachable_within_large_budget_counts_all_rooms(chain_spec) -> None:
    assert reachable_within(chain_spec, "A", 10) == 3


def test_blocked_door_yes_no_classes(chain_spec) -> None:
    severing = primary_solve(chain_spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D1"})
    redundant = primary_solve(chain_spec, "blocked_door", {"start_room": "A", "exit_label": "E1", "door_id": "D2"})
    assert (severing, redundant) == ("No", "Yes")


def test_multi_floor_route_crosses_the_staircase(multi_floor_spec) -> None:
    assert shortest_transitions(multi_floor_spec, "A", "E1") == 3
    assert shortest_transitions(multi_floor_spec, "B", "E1") == 4


def test_blocking_the_only_staircase_disconnects_the_upper_floor(multi_floor_spec) -> None:
    assert shortest_transitions(multi_floor_spec, "A", "E1", frozenset({"D2"})) == -1


def test_identical_coordinates_do_not_connect_floors(multi_floor_spec) -> None:
    assert not any({d.a_room, d.b_room} == {"B", "D"} for d in multi_floor_spec.doors if d.b_room is not None)
    assert shortest_transitions(multi_floor_spec, "B", "E1") > 1


def test_unknown_task_type_raises(cycle_spec) -> None:
    with pytest.raises(KeyError):
        primary_solve(cycle_spec, "teleportation", {"start_room": "A"})


def test_reachable_count_is_zero_for_unknown_start(cycle_spec) -> None:
    assert reachable_within(cycle_spec, "Z", 3) == 0


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_solvers_agree_on_generated_tasks(task_type: str, difficulty: int) -> None:
    seed = 70_000 + difficulty * 97 + TASK_TYPES.index(task_type)
    record, spec, _image = build_task(task_type=task_type, difficulty=difficulty, seed=seed, scene_id=f"fp-agree-{task_type}-{difficulty}", difficulty_config=CONFIG)
    primary = primary_solve(spec, task_type, record["query"])
    alternative = alternative_solve(spec, task_type, record["query"])
    assert primary == alternative
    assert type(primary) is type(alternative)
    assert record["validation"]["primary_answer"] == primary
    assert record["validation"]["alternative_answer"] == alternative
    assert 2 in record["validation"]["gates_passed"]


def test_solvers_agree_across_many_seeds() -> None:
    mismatches = []
    for index in range(12):
        record, spec, _ = build_task(task_type="critical_door", difficulty=2, seed=900_000 + index, scene_id=f"fp-agree-crit-{index}", difficulty_config=CONFIG)
        primary = primary_solve(spec, "critical_door", record["query"])
        alternative = alternative_solve(spec, "critical_door", record["query"])
        if primary != alternative:
            mismatches.append((record["id"], primary, alternative))
    assert mismatches == []


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_cell_generates_a_contract_valid_scene(task_type: str, difficulty: int) -> None:
    built = GENERATORS[task_type](difficulty, seed=424_242, config=CONFIG).generate(f"fp-gen-{task_type}-{difficulty}")
    assert built.spec.task_type == task_type
    assert built.spec.difficulty == difficulty
    assert scene_problems(built.spec) == []
    assert query_problems(built.spec, task_type, built.query) == []
    assert built.question.strip()
    assert built.spec.exit_labels


@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_multi_floor_scenes_really_use_floors_and_staircases(difficulty: int) -> None:
    built = GENERATORS["multi_floor"](difficulty, seed=555_001, config=CONFIG).generate(f"fp-gen-multi-{difficulty}")
    spec = built.spec
    assert len(spec.floors) >= 2
    assert len(spec.floors) == int(resolve_knobs("multi_floor", difficulty, CONFIG)["floors"])
    assert any(door.kind == "stair" for door in spec.doors)
    assert spec.room(built.query["start_room"]).floor == len(spec.floors) - 1
    assert spec.exit_door(built.query["exit_label"]).floor == 0


@pytest.mark.parametrize("difficulty", [2, 3])
def test_one_way_task_contains_arrows(difficulty: int) -> None:
    built = GENERATORS["one_way_doors"](difficulty, seed=777_001, config=CONFIG).generate(f"fp-gen-oneway-{difficulty}")
    assert any(door.is_one_way for door in built.spec.doors)


@pytest.mark.parametrize("task_type", ["shortest_route", "blocked_door", "reachable_rooms"])
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_directional_constraints_are_isolated_to_t5(task_type: str, difficulty: int) -> None:
    built = GENERATORS[task_type](difficulty, seed=333_001, config=CONFIG).generate(f"fp-gen-iso-{task_type}-{difficulty}")
    assert not any(door.is_one_way for door in built.spec.doors)


def test_critical_door_label_mode_has_exactly_one_answer() -> None:
    found_label_mode = False
    for seed in range(20):
        built = GENERATORS["critical_door"](2, seed=800_000 + seed, config=CONFIG).generate(f"fp-gen-crit-{seed}")
        critical = alt_critical_doors(built.spec, built.query["start_room"], built.query["exit_label"])
        if built.query["mode"] == "label":
            found_label_mode = True
            assert len(critical) == 1
        else:
            assert len(critical) != 1
    assert found_label_mode


def test_reachable_budget_is_informative() -> None:
    built = GENERATORS["reachable_rooms"](2, seed=606_001, config=CONFIG).generate("fp-gen-reach")
    assert 1 <= int(built.query["max_transitions"]) <= 6


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_task_records_carry_the_shared_schema(task_type: str) -> None:
    record, _spec, payload = build_task(task_type=task_type, difficulty=1, seed=123_456, scene_id=f"fp-schema-{task_type}", difficulty_config=CONFIG)
    for key in ("id", "task_type", "difficulty", "seed", "image", "image_sha256", "question", "answer", "answer_type", "spec", "knobs", "validation"):
        assert key in record
    assert record["image"] == f"images/{record['id']}.png"
    assert len(record["image_sha256"]) == 64
    assert payload.startswith(b"\x89PNG")
    assert record["validation"]["passed"] is True
    assert record["validation"]["gates_passed"] == [1, 2, 3, 4, 5]
    assert record["validation"]["reviewer_notes"] == "" or record["validation"]["review_required"]


def test_difficulty_config_file_matches_the_documented_defaults() -> None:
    assert CONFIG == DEFAULT_DIFFICULTY


def test_difficulty_knobs_scale_reasoning_complexity() -> None:
    easy = resolve_knobs("shortest_route", 1, CONFIG)
    medium = resolve_knobs("shortest_route", 2, CONFIG)
    hard = resolve_knobs("shortest_route", 3, CONFIG)
    assert easy["rooms"] < medium["rooms"] < hard["rooms"]
    assert easy["extra_doors"] < medium["extra_doors"] < hard["extra_doors"]


def test_task_overrides_win_over_level_defaults() -> None:
    knobs = resolve_knobs("blocked_door", 1, CONFIG)
    assert knobs["extra_doors"] == 1
    assert knobs["one_way"] == 0


def test_bigger_difficulty_means_more_rooms_on_average() -> None:
    averages = {}
    for difficulty in (1, 2, 3):
        counts = [
            len(build_task(task_type="shortest_route", difficulty=difficulty, seed=500_000 + difficulty * 1_000 + idx, scene_id=f"fp-diff-{difficulty}-{idx}", difficulty_config=CONFIG)[0]["spec"]["rooms"])
            for idx in range(4)
        ]
        averages[difficulty] = sum(counts) / len(counts)
    assert averages[1] < averages[2] < averages[3]


def test_unknown_difficulty_rejected() -> None:
    with pytest.raises(ValueError):
        GENERATORS["shortest_route"](4, seed=1, config=CONFIG)


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_generated_plans_are_readable(task_type: str, difficulty: int) -> None:
    record, spec, _ = build_task(task_type=task_type, difficulty=difficulty, seed=810_000 + difficulty * 31 + TASK_TYPES.index(task_type), scene_id=f"fp-read-{task_type}-{difficulty}", difficulty_config=CONFIG)
    assert check_label_fit(spec) == []
    assert 4 in record["validation"]["gates_passed"]


def test_every_symbol_used_is_explained_by_the_legend() -> None:
    record, spec, _ = build_task(task_type="multi_floor", difficulty=3, seed=820_001, scene_id="fp-legend", difficulty_config=CONFIG)
    present = {kind for kind, _text in legend_entries(spec)}
    assert required_legend_keys(spec) <= present
    assert any(door.is_one_way for door in spec.doors)
    assert 4 in record["validation"]["gates_passed"]


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_question_states_its_convention(task_type: str) -> None:
    record, _spec, _ = build_task(task_type=task_type, difficulty=2, seed=830_000 + TASK_TYPES.index(task_type), scene_id=f"fp-convention-{task_type}", difficulty_config=CONFIG)
    lowered = record["question"].lower()
    for alternatives in REQUIRED_CONCEPTS[task_type]:
        assert any(word in lowered for word in alternatives)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_question_never_leaks_the_answer(task_type: str) -> None:
    record, _spec, _ = build_task(task_type=task_type, difficulty=2, seed=840_000 + TASK_TYPES.index(task_type), scene_id=f"fp-leak-{task_type}", difficulty_config=CONFIG)
    checks = {check["name"]: check for check in record["validation"]["checks"]}
    assert checks["no_answer_leakage"]["passed"], checks["no_answer_leakage"]["detail"]
    assert checks["referents_visible"]["passed"], checks["referents_visible"]["detail"]


def test_room_labels_are_drawn_at_a_legible_size() -> None:
    for difficulty in (1, 2, 3):
        _record, spec, _ = build_task(task_type="shortest_route", difficulty=difficulty, seed=850_000 + difficulty, scene_id=f"fp-font-{difficulty}", difficulty_config=CONFIG)
        for room in spec.rooms:
            style = room_label_style(room)
            assert style is not None and style[0] >= 10


@pytest.mark.parametrize("task_type", ["shortest_route", "critical_door", "multi_floor"])
def test_same_seed_reproduces_every_artefact(task_type: str) -> None:
    kwargs: dict[str, Any] = {"task_type": task_type, "difficulty": 2, "seed": 31_337, "scene_id": "fp-determinism", "difficulty_config": CONFIG}
    first, first_spec, first_image = build_task(**kwargs)
    second, second_spec, second_image = build_task(**kwargs)
    assert first_spec.model_dump(mode="json") == second_spec.model_dump(mode="json")
    assert first["question"] == second["question"]
    assert first["answer"] == second["answer"]
    assert first_image == second_image
    assert first["spec_sha256"] == second["spec_sha256"]
    assert first["image_sha256"] == second["image_sha256"]


def test_record_can_be_regenerated_from_its_own_seed() -> None:
    record, _spec, _image = build_task(task_type="one_way_doors", difficulty=3, seed=99_001, scene_id="fp-regenerate", difficulty_config=CONFIG)
    passed, detail = check_determinism(record, CONFIG)
    assert passed, detail


def test_different_seeds_produce_different_scenes() -> None:
    _, first_spec, _ = build_task(task_type="shortest_route", difficulty=1, seed=1, scene_id="fp-seed-a", difficulty_config=CONFIG)
    _, second_spec, _ = build_task(task_type="shortest_route", difficulty=1, seed=2, scene_id="fp-seed-b", difficulty_config=CONFIG)
    assert first_spec.model_dump(mode="json") != second_spec.model_dump(mode="json")


def test_rendering_is_byte_identical(cycle_spec) -> None:
    assert render_png_bytes(cycle_spec) == render_png_bytes(cycle_spec)


def test_render_does_not_mutate_the_spec(cycle_spec) -> None:
    before = cycle_spec.model_dump(mode="json")
    render_png_bytes(cycle_spec)
    assert cycle_spec.model_dump(mode="json") == before


def _write_test_config(tmp_path: Path) -> Path:
    config = {"dataset": "test", "version": "1.0.0", "base_seed": 20261124, "per_cell": 1, "max_attempts_per_task": 80, "task_types": list(TASK_TYPES), "difficulties": [1, 2, 3]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_small_dataset_is_complete_and_verifiable(tmp_path: Path) -> None:
    out = tmp_path / "dataset"
    report = generate_dataset(_write_test_config(tmp_path), out, quiet=True)
    assert report["counts"]["valid"] == 18
    assert report["counts"]["complete_cells"] == 18
    assert report["determinism"]["checked"] == 6
    assert report["determinism"]["passed"] == 6
    for name in ("tasks.jsonl", "rejections.jsonl", "candidate_rejections.jsonl", "review_queue.jsonl", "validation_report.json", "manifest.json"):
        assert (out / name).exists(), name
    records = load_tasks(out / "tasks.jsonl")
    assert len(records) == 18
    for record in records:
        assert (out / record["image"]).exists()
        assert json.loads((out / "scenes" / f"{record['id']}.json").read_text("utf-8")) == record["spec"]
        assert record["validation"]["passed"] is True
    summary = verify_dataset(out)
    assert summary["ok"], summary["problems"]
    assert summary["verified"] == 18


def test_image_tampering_is_detected(tmp_path: Path) -> None:
    out = tmp_path / "dataset"
    generate_dataset(_write_test_config(tmp_path), out, quiet=True)
    image_path = out / load_tasks(out / "tasks.jsonl")[0]["image"]
    image_path.write_bytes(image_path.read_bytes() + b"\x00")
    summary = verify_dataset(out)
    assert not summary["ok"]
    assert any("image hash mismatch" in p for p in summary["problems"])


def test_answer_tampering_is_detected(tmp_path: Path) -> None:
    out = tmp_path / "dataset"
    generate_dataset(_write_test_config(tmp_path), out, quiet=True)
    records = load_tasks(out / "tasks.jsonl")
    records[0]["answer"] = "-999"
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    summary = verify_dataset(out)
    assert not summary["ok"]
    assert any("answer mismatch" in p for p in summary["problems"])


def test_rejections_are_logged_separately(tmp_path: Path) -> None:
    out = tmp_path / "dataset"
    report = generate_dataset(_write_test_config(tmp_path), out, quiet=True)
    rejections = [json.loads(line) for line in (out / "rejections.jsonl").read_text("utf-8").splitlines() if line.strip()]
    assert len(rejections) == report["counts"]["rejected"]
    for rejection in rejections:
        assert rejection["stage"] in {"generation", "validation"}
        assert rejection["reason"]
