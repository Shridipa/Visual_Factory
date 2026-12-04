"""Unit tests for temperature, seed, and repeatability cache-key wiring."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from eval.clients import GeminiEvaluator
from eval.clients import OpenRouterEvaluator
from eval.core import BlindedTask
from eval.run_eval import run_evaluation


def test_gemini_evaluator_passes_temperature_seed_and_optional_thinking(tmp_path: Path) -> None:
    img = tmp_path / "plan.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    task = BlindedTask(
        id="fp-test-temp",
        task_type="shortest_route",
        difficulty=1,
        image_path=img,
        image_sha256="0" * 64,
        question="What is the minimum number of doors?",
        answer_type="int",
    )

    captured = []

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.append(kwargs["config"])
            return SimpleNamespace(text="3")

    ev_det = GeminiEvaluator(
        model="gemini-3.8-flash",
        thinking_level="LOW",
        temperature=0.0,
        seed=42,
        client=SimpleNamespace(models=FakeModels()),
    )
    res_det = ev_det.infer(task)
    assert res_det.error is None
    assert captured[0].temperature == 0.0
    assert captured[0].seed == 42
    assert str(captured[0].thinking_config.thinking_level).endswith("LOW")

    ev_nothink = GeminiEvaluator(
        model="gemini-2.5-flash",
        thinking_level="NONE",
        temperature=0.0,
        seed=7,
        client=SimpleNamespace(models=FakeModels()),
    )
    ev_nothink.infer(task)
    assert captured[1].thinking_config is None
    assert captured[1].temperature == 0.0
    assert captured[1].seed == 7


def test_openrouter_evaluator_includes_temperature_and_seed_only_when_set(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    ev_default = OpenRouterEvaluator(max_retries=0)
    p_default = ev_default.build_payload(prompt_text="Hi", image_bytes=None)
    assert "temperature" not in p_default
    assert "seed" not in p_default

    ev_det = OpenRouterEvaluator(temperature=0.0, seed=123, max_retries=0)
    p_det = ev_det.build_payload(prompt_text="Hi", image_bytes=None)
    assert p_det["temperature"] == 0.0
    assert p_det["seed"] == 123


def test_run_evaluation_records_temperature_seed_and_isolates_run_tags(tmp_path: Path) -> None:
    class FakeEval:
        def __init__(self) -> None:
            self.calls = 0

        def infer(self, task: BlindedTask):
            from eval.clients import InferenceResult

            self.calls += 1
            return InferenceResult(raw_text="2", latency_ms=10.0, attempts=1)

    out_dir = tmp_path / "repeat"
    ev = FakeEval()
    s1 = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=out_dir,
        provider="ollama",
        model="qwen3-vl:4b-instruct",
        temperature=0.0,
        seed=42,
        run_tag="run1",
        limit=2,
        evaluator=ev,
    )
    assert ev.calls == 2
    assert s1["run_manifest"]["inference_settings"]["temperature"] == 0.0
    assert s1["run_manifest"]["inference_settings"]["seed"] == 42
    assert s1["run_manifest"]["inference_settings"]["run_tag"] == "run1"

    # Same run_tag should hit cache (0 new calls); new run_tag must execute fresh calls.
    run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=out_dir,
        provider="ollama",
        model="qwen3-vl:4b-instruct",
        temperature=0.0,
        seed=42,
        run_tag="run1",
        limit=2,
        evaluator=ev,
    )
    assert ev.calls == 2

    run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=out_dir,
        provider="ollama",
        model="qwen3-vl:4b-instruct",
        temperature=0.0,
        seed=42,
        run_tag="run2",
        limit=2,
        evaluator=ev,
    )
    assert ev.calls == 4
