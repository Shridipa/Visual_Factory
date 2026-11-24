"""Gate 4 (unambiguity and readability) checks on real generated tasks."""

from __future__ import annotations

import pytest

from factory.dataset import build_task
from factory.difficulty import load_difficulty_config
from factory.render import (
    check_label_fit,
    legend_entries,
    required_legend_keys,
    room_label_style,
)
from factory.spec import TASK_TYPES
from factory.templates import REQUIRED_CONCEPTS

CONFIG = load_difficulty_config()


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_generated_plans_are_readable(task_type: str, difficulty: int) -> None:
    record, spec, _ = build_task(
        task_type=task_type,
        difficulty=difficulty,
        seed=810_000 + difficulty * 31 + TASK_TYPES.index(task_type),
        scene_id=f"fp-read-{task_type}-{difficulty}",
        difficulty_config=CONFIG,
    )
    assert check_label_fit(spec) == []
    assert 4 in record["validation"]["gates_passed"]


def test_every_symbol_used_is_explained_by_the_legend() -> None:
    record, spec, _ = build_task(
        task_type="multi_floor",
        difficulty=3,
        seed=820_001,
        scene_id="fp-legend",
        difficulty_config=CONFIG,
    )
    present = {kind for kind, _text in legend_entries(spec)}
    assert required_legend_keys(spec) <= present
    assert any(door.is_one_way for door in spec.doors)
    assert 4 in record["validation"]["gates_passed"]


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_question_states_its_convention(task_type: str) -> None:
    record, _spec, _ = build_task(
        task_type=task_type,
        difficulty=2,
        seed=830_000 + TASK_TYPES.index(task_type),
        scene_id=f"fp-convention-{task_type}",
        difficulty_config=CONFIG,
    )
    lowered = record["question"].lower()
    for alternatives in REQUIRED_CONCEPTS[task_type]:
        assert any(word in lowered for word in alternatives)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_question_never_leaks_the_answer(task_type: str) -> None:
    record, _spec, _ = build_task(
        task_type=task_type,
        difficulty=2,
        seed=840_000 + TASK_TYPES.index(task_type),
        scene_id=f"fp-leak-{task_type}",
        difficulty_config=CONFIG,
    )
    checks = {check["name"]: check for check in record["validation"]["checks"]}
    assert checks["no_answer_leakage"]["passed"], checks["no_answer_leakage"]["detail"]
    assert checks["referents_visible"]["passed"], checks["referents_visible"]["detail"]


def test_room_labels_are_drawn_at_a_legible_size() -> None:
    for difficulty in (1, 2, 3):
        _record, spec, _ = build_task(
            task_type="shortest_route",
            difficulty=difficulty,
            seed=850_000 + difficulty,
            scene_id=f"fp-font-{difficulty}",
            difficulty_config=CONFIG,
        )
        for room in spec.rooms:
            style = room_label_style(room)
            assert style is not None
            assert style[0] >= 10
