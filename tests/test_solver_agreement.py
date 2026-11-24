"""Gate 2 across generated tasks: the two independent solvers must agree."""

from __future__ import annotations

import pytest

from factory.dataset import build_task
from factory.difficulty import load_difficulty_config
from factory.solvers import solve as primary_solve
from factory.solvers_alt import solve as alternative_solve
from factory.spec import TASK_TYPES

CONFIG = load_difficulty_config()


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_solvers_agree_on_generated_tasks(task_type: str, difficulty: int) -> None:
    seed = 70_000 + difficulty * 97 + TASK_TYPES.index(task_type)
    record, spec, _image = build_task(
        task_type=task_type,
        difficulty=difficulty,
        seed=seed,
        scene_id=f"fp-agree-{task_type}-{difficulty}",
        difficulty_config=CONFIG,
    )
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
        record, spec, _ = build_task(
            task_type="critical_door",
            difficulty=2,
            seed=900_000 + index,
            scene_id=f"fp-agree-crit-{index}",
            difficulty_config=CONFIG,
        )
        primary = primary_solve(spec, "critical_door", record["query"])
        alternative = alternative_solve(spec, "critical_door", record["query"])
        if primary != alternative:
            mismatches.append((record["id"], primary, alternative))
    assert mismatches == []
