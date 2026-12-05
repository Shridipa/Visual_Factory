from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "BlindedTask": "core",
    "DEFAULT_SELECTION_SEED": "core",
    "ParseResult": "core",
    "SYSTEM_INSTRUCTION": "core",
    "build_prompt_text": "core",
    "load_blinded_tasks": "core",
    "parse_answer": "core",
    "score_predictions": "core",
    "select_stratified_18_v2": "core",
    "wilson_ci": "core",
    "DEFAULT_OPENROUTER_MODEL": "clients",
    "GeminiEvaluator": "clients",
    "InferenceResult": "clients",
    "OllamaEvaluator": "clients",
    "OpenRouterEvaluator": "clients",
    "PredictionCache": "clients",
    "make_cache_key": "clients",
    "run_evaluation": "run_eval",
    "generate_m4_analysis": "benchmark",
    "run_demo": "benchmark",
}

__all__ = (
    "DEFAULT_OPENROUTER_MODEL",
    "DEFAULT_SELECTION_SEED",
    "SYSTEM_INSTRUCTION",
    "BlindedTask",
    "GeminiEvaluator",
    "InferenceResult",
    "OllamaEvaluator",
    "OpenRouterEvaluator",
    "ParseResult",
    "PredictionCache",
    "build_prompt_text",
    "generate_m4_analysis",
    "load_blinded_tasks",
    "make_cache_key",
    "parse_answer",
    "run_demo",
    "run_evaluation",
    "score_predictions",
    "select_stratified_18_v2",
    "wilson_ci",
)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
