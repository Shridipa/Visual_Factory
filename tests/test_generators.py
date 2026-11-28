"""Generator contracts, difficulty wiring and single-skill isolation."""

from __future__ import annotations

import pytest

from factory.dataset import build_task
from factory.difficulty import DEFAULT_DIFFICULTY, load_difficulty_config, resolve_knobs
from factory.generators import GENERATORS
from factory.solvers_alt import critical_doors
from factory.spec import TASK_TYPES, query_problems, scene_problems

CONFIG = load_difficulty_config()


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_cell_generates_a_contract_valid_scene(task_type: str, difficulty: int) -> None:
    built = GENERATORS[task_type](difficulty, seed=424_242, config=CONFIG).generate(
        f"fp-gen-{task_type}-{difficulty}"
    )
    assert built.spec.task_type == task_type
    assert built.spec.difficulty == difficulty
    assert scene_problems(built.spec) == []
    assert query_problems(built.spec, task_type, built.query) == []
    assert built.question.strip()
    assert built.spec.exit_labels


@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_multi_floor_scenes_really_use_floors_and_staircases(difficulty: int) -> None:
    built = GENERATORS["multi_floor"](difficulty, seed=555_001, config=CONFIG).generate(
        f"fp-gen-multi-{difficulty}"
    )
    spec = built.spec
    assert len(spec.floors) >= 2
    assert len(spec.floors) == int(resolve_knobs("multi_floor", difficulty, CONFIG)["floors"])
    assert any(door.kind == "stair" for door in spec.doors)
    # The person starts on the top floor and the exit is on the ground floor.
    assert spec.room(built.query["start_room"]).floor == len(spec.floors) - 1
    assert spec.exit_door(built.query["exit_label"]).floor == 0


@pytest.mark.parametrize("difficulty", [2, 3])
def test_one_way_task_contains_arrows(difficulty: int) -> None:
    built = GENERATORS["one_way_doors"](difficulty, seed=777_001, config=CONFIG).generate(
        f"fp-gen-oneway-{difficulty}"
    )
    assert any(door.is_one_way for door in built.spec.doors)


@pytest.mark.parametrize("task_type", ["shortest_route", "blocked_door", "reachable_rooms"])
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_directional_constraints_are_isolated_to_t5(task_type: str, difficulty: int) -> None:
    built = GENERATORS[task_type](difficulty, seed=333_001, config=CONFIG).generate(
        f"fp-gen-iso-{task_type}-{difficulty}"
    )
    assert not any(door.is_one_way for door in built.spec.doors)


def test_critical_door_label_mode_has_exactly_one_answer() -> None:
    found_label_mode = False
    for seed in range(20):
        built = GENERATORS["critical_door"](2, seed=800_000 + seed, config=CONFIG).generate(
            f"fp-gen-crit-{seed}"
        )
        critical = critical_doors(
            built.spec, built.query["start_room"], built.query["exit_label"]
        )
        if built.query["mode"] == "label":
            found_label_mode = True
            assert len(critical) == 1
        else:
            assert len(critical) != 1
    assert found_label_mode, "no label-mode critical-door task was produced"


def test_reachable_budget_is_informative() -> None:
    built = GENERATORS["reachable_rooms"](2, seed=606_001, config=CONFIG).generate("fp-gen-reach")
    assert 1 <= int(built.query["max_transitions"]) <= 6


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_task_records_carry_the_shared_schema(task_type: str) -> None:
    record, _spec, payload = build_task(
        task_type=task_type,
        difficulty=1,
        seed=123_456,
        scene_id=f"fp-schema-{task_type}",
        difficulty_config=CONFIG,
    )
    for key in (
        "id",
        "task_type",
        "difficulty",
        "seed",
        "image",
        "image_sha256",
        "question",
        "answer",
        "answer_type",
        "spec",
        "knobs",
        "validation",
    ):
        assert key in record
    assert record["image"] == f"images/{record['id']}.png"
    assert len(record["image_sha256"]) == 64
    assert payload.startswith(b"\x89PNG")
    assert record["validation"]["passed"] is True
    assert record["validation"]["gates_passed"] == [1, 2, 3, 4, 5]
    assert record["validation"]["reviewer_notes"] == "" or record["validation"][
        "review_required"
    ]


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
    assert knobs["extra_doors"] == 1  # calibrated redundant door for balanced Yes/No split
    assert knobs["one_way"] == 0


def test_bigger_difficulty_means_more_rooms_on_average() -> None:
    averages = {}
    for difficulty in (1, 2, 3):
        counts = []
        for index in range(4):
            record, _spec, _ = build_task(
                task_type="shortest_route",
                difficulty=difficulty,
                seed=500_000 + difficulty * 1_000 + index,
                scene_id=f"fp-diff-{difficulty}-{index}",
                difficulty_config=CONFIG,
            )
            counts.append(len(record["spec"]["rooms"]))
        averages[difficulty] = sum(counts) / len(counts)
    assert averages[1] < averages[2] < averages[3]


def test_unknown_difficulty_rejected() -> None:
    with pytest.raises(ValueError):
        GENERATORS["shortest_route"](4, seed=1, config=CONFIG)
