from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "difficulty.json"

DEFAULT_DIFFICULTY: dict[str, Any] = {
    "version": "1.0.0",
    "levels": {
        "1": {"grid_width": 24, "grid_height": 18, "rooms": 6, "extra_doors": 0, "blocked_doors": 0, "one_way": 0, "distractors": 1, "floors": 1, "extra_stairs": 0, "label_noise": 0.0, "rotation": 0, "contrast": 1.0},
        "2": {"grid_width": 30, "grid_height": 22, "rooms": 9, "extra_doors": 2, "blocked_doors": 1, "one_way": 1, "distractors": 3, "floors": 1, "extra_stairs": 0, "label_noise": 0.25, "rotation": 0, "contrast": 0.95},
        "3": {"grid_width": 36, "grid_height": 26, "rooms": 13, "extra_doors": 4, "blocked_doors": 2, "one_way": 2, "distractors": 5, "floors": 1, "extra_stairs": 1, "label_noise": 0.5, "rotation": 0, "contrast": 0.9},
    },
    "task_overrides": {
        "shortest_route": {"1": {"one_way": 0}, "2": {"one_way": 0}, "3": {"one_way": 0}},
        "blocked_door": {"1": {"one_way": 0, "extra_doors": 1}, "2": {"one_way": 0, "extra_doors": 3}, "3": {"one_way": 0, "extra_doors": 4}},
        "critical_door": {"1": {"one_way": 0, "blocked_doors": 0, "extra_doors": 1, "distractors": 1}, "2": {"one_way": 0, "blocked_doors": 0, "extra_doors": 2}, "3": {"one_way": 0, "blocked_doors": 0, "extra_doors": 3}},
        "reachable_rooms": {"1": {"one_way": 0}, "2": {"one_way": 0}, "3": {"one_way": 0}},
        "one_way_doors": {"1": {"extra_doors": 2, "blocked_doors": 0}, "2": {"extra_doors": 3, "blocked_doors": 0}, "3": {"extra_doors": 5, "blocked_doors": 1}},
        "multi_floor": {
            "1": {"floors": 2, "rooms": 5, "grid_width": 26, "grid_height": 18, "rotation": 0, "one_way": 0, "extra_doors": 0, "blocked_doors": 0},
            "2": {"floors": 2, "rooms": 6, "grid_width": 30, "grid_height": 20, "one_way": 0, "extra_doors": 1, "blocked_doors": 1},
            "3": {"floors": 3, "rooms": 5, "grid_width": 30, "grid_height": 20, "one_way": 1, "extra_doors": 2, "blocked_doors": 1},
        },
    },
}

KNOB_KEYS = tuple(DEFAULT_DIFFICULTY["levels"]["1"].keys())


def _check_shape(data: dict[str, Any]) -> None:
    if "levels" not in data or "task_overrides" not in data:
        raise ValueError("difficulty config must define 'levels' and 'task_overrides'")
    for level in ("1", "2", "3"):
        if level not in data["levels"]:
            raise ValueError(f"difficulty config missing level {level}")
        missing = [key for key in KNOB_KEYS if key not in data["levels"][level]]
        if missing:
            raise ValueError(f"difficulty level {level} missing knobs {missing}")


def load_difficulty_config(path: Path | None = None) -> dict[str, Any]:
    target = path or CONFIG_PATH
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
        _check_shape(data)
        return data
    return copy.deepcopy(DEFAULT_DIFFICULTY)


def resolve_knobs(task_type: str, difficulty: int, config: dict[str, Any] | None = None) -> dict[str, Any]:
    if difficulty not in (1, 2, 3):
        raise ValueError(f"difficulty must be 1..3, got {difficulty}")
    data = config or load_difficulty_config()
    knobs = copy.deepcopy(data["levels"][str(difficulty)])
    knobs.update(copy.deepcopy(data["task_overrides"].get(task_type, {}).get(str(difficulty), {})))
    knobs["difficulty"] = difficulty
    knobs["task_type"] = task_type
    return knobs


def difficulty_profiles(config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    data = config or load_difficulty_config()
    return copy.deepcopy(data["levels"])
