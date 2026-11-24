"""Visual Task Factory - ML task generation and ground-truth subsystem.

Owned by ML Member 1 (task design, spatial reasoning, ground truth). The
evaluation/benchmarking layer is owned by ML Member 2 and is intentionally not
part of this package.
"""

from __future__ import annotations

from .difficulty import difficulty_profiles, resolve_knobs
from .generators import GENERATORS, BaseGenerator, Built, RejectTask
from .render import render_png_bytes, render_scene
from .spec import (
    GENERATOR_VERSION,
    SPEC_VERSION,
    TASK_TYPES,
    SceneSpec,
    SceneValidationError,
    scene_problems,
)

__all__ = [
    "SPEC_VERSION",
    "GENERATOR_VERSION",
    "TASK_TYPES",
    "SceneSpec",
    "SceneValidationError",
    "scene_problems",
    "GENERATORS",
    "BaseGenerator",
    "Built",
    "RejectTask",
    "resolve_knobs",
    "difficulty_profiles",
    "render_scene",
    "render_png_bytes",
]
