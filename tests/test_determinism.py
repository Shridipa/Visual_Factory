"""Seed determinism: spec, image, question and answer are reproducible."""

from __future__ import annotations

import pytest

from factory.dataset import build_task, check_determinism
from factory.difficulty import load_difficulty_config
from factory.render import render_png_bytes

CONFIG = load_difficulty_config()


@pytest.mark.parametrize("task_type", ["shortest_route", "critical_door", "multi_floor"])
def test_same_seed_reproduces_every_artefact(task_type: str) -> None:
    kwargs = dict(
        task_type=task_type,
        difficulty=2,
        seed=31_337,
        scene_id="fp-determinism",
        difficulty_config=CONFIG,
    )
    first, first_spec, first_image = build_task(**kwargs)
    second, second_spec, second_image = build_task(**kwargs)

    assert first_spec.model_dump(mode="json") == second_spec.model_dump(mode="json")
    assert first["question"] == second["question"]
    assert first["answer"] == second["answer"]
    assert first_image == second_image
    assert first["spec_sha256"] == second["spec_sha256"]
    assert first["image_sha256"] == second["image_sha256"]


def test_record_can_be_regenerated_from_its_own_seed() -> None:
    record, _spec, _image = build_task(
        task_type="one_way_doors",
        difficulty=3,
        seed=99_001,
        scene_id="fp-regenerate",
        difficulty_config=CONFIG,
    )
    passed, detail = check_determinism(record, CONFIG)
    assert passed, detail


def test_different_seeds_produce_different_scenes() -> None:
    first, first_spec, _ = build_task(
        task_type="shortest_route",
        difficulty=1,
        seed=1,
        scene_id="fp-seed-a",
        difficulty_config=CONFIG,
    )
    second, second_spec, _ = build_task(
        task_type="shortest_route",
        difficulty=1,
        seed=2,
        scene_id="fp-seed-b",
        difficulty_config=CONFIG,
    )
    assert first_spec.model_dump(mode="json") != second_spec.model_dump(mode="json")


def test_rendering_is_byte_identical(cycle_spec) -> None:
    assert render_png_bytes(cycle_spec) == render_png_bytes(cycle_spec)


def test_render_does_not_mutate_the_spec(cycle_spec) -> None:
    before = cycle_spec.model_dump(mode="json")
    render_png_bytes(cycle_spec)
    assert cycle_spec.model_dump(mode="json") == before
