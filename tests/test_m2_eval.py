"""Unit tests for M2 evaluation foundation (no live Gemini API calls)."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.clients import PredictionCache, make_cache_key
from eval.clients import GeminiEvaluator, InferenceResult
from eval.core import parse_answer
from eval.core import BlindedTask, load_blinded_tasks
from eval.run_eval import run_evaluation
from eval.core import score_predictions, wilson_ci


def test_blinded_task_never_exposes_ground_truth_fields() -> None:
    field_names = {f.name for f in fields(BlindedTask)}
    forbidden = {"answer", "spec", "query", "validation", "knobs", "answer_semantics"}
    assert field_names.isdisjoint(forbidden)


def test_load_blinded_tasks_from_frozen_pilot() -> None:
    tasks = load_blinded_tasks("tasks/pilot_v2")
    assert len(tasks) == 180
    assert all(task.image_path.exists() for task in tasks)
    assert all(task.question.strip() for task in tasks)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4", 4),
        ("  -1 ", -1),
        ("Step 1: A -> B. Final Answer: 6", 6),
        ("After checking arrows, it is impossible. Answer: -1", -1),
        ("The shortest route takes 3 doors.", 3),
    ],
)
def test_parse_int_answers(raw: str, expected: int) -> None:
    res = parse_answer(raw, "int", "shortest_route")
    assert res.parse_ok is True
    assert res.parsed == expected


def test_parse_yes_no_and_door_labels() -> None:
    yn = parse_answer("Answer: no", "str", "blocked_door")
    assert yn.parse_ok is True
    assert yn.parsed == "No"

    door = parse_answer("The critical bridge is Door d5.", "str", "critical_door")
    assert door.parse_ok is True
    assert door.parsed == "D5"


def test_parse_failures_are_separated_from_wrong_answers() -> None:
    empty = parse_answer("   ", "int", "shortest_route")
    assert empty.parse_ok is False
    assert empty.error == "empty_response"

    bad_int = parse_answer("I cannot see the exit.", "int", "shortest_route")
    assert bad_int.parse_ok is False
    assert bad_int.error == "no_integer_found"

    bad_door = parse_answer("There is no door.", "str", "critical_door")
    assert bad_door.parse_ok is False
    assert bad_door.error == "no_door_label_found"


def test_prediction_cache_skips_hits_and_retries_errors(tmp_path: Path) -> None:
    cache_file = tmp_path / "predictions.jsonl"
    cache = PredictionCache(cache_file)
    k_ok = make_cache_key(
        task_id="t1",
        image_sha256="abc",
        prompt_hash="p1",
        model="gemini-3.8-flash",
        thinking_level="MEDIUM",
        max_output_tokens=4096,
    )
    k_diff_level = make_cache_key(
        task_id="t1",
        image_sha256="abc",
        prompt_hash="p1",
        model="gemini-3.8-flash",
        thinking_level="HIGH",
        max_output_tokens=4096,
    )
    k_err = make_cache_key(
        task_id="t2",
        image_sha256="def",
        prompt_hash="p2",
        model="gemini-3.8-flash",
        thinking_level="MEDIUM",
        max_output_tokens=4096,
    )
    assert k_ok != k_diff_level
    cache.put({"cache_key": k_ok, "task_id": "t1", "inference_error": None, "parsed_answer": 3})
    cache.put({"cache_key": k_err, "task_id": "t2", "inference_error": "TimeoutError"})

    reloaded = PredictionCache(cache_file)
    assert reloaded.get(k_ok) is not None
    assert reloaded.get(k_err) is None  # failed calls must be retried on resume


def test_gemini_evaluator_uses_thinking_level_and_preserves_error_telemetry(tmp_path: Path) -> None:
    from google.genai import errors

    img = tmp_path / "plan.png"
    img.write_bytes(b"fake-png-bytes")
    task = BlindedTask(
        id="fp-test-1",
        task_type="shortest_route",
        difficulty=1,
        image_path=img,
        image_sha256="0" * 64,
        question="What is the minimum number of doors?",
        answer_type="int",
    )

    captured_configs = []

    class FlakyModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs):
            captured_configs.append(kwargs["config"])
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient 503")
            return SimpleNamespace(text="4")

    fake_client = SimpleNamespace(models=FlakyModels())
    evaluator = GeminiEvaluator(
        max_retries=2, retry_backoff_seconds=0.0, client=fake_client
    )
    res = evaluator.infer(task)
    assert res.error is None
    assert res.raw_text == "4"
    assert res.attempts == 2
    assert len(res.attempt_latencies_ms) == 2
    cfg = captured_configs[0]
    assert cfg.temperature is None
    assert cfg.max_output_tokens == 4096
    assert str(cfg.thinking_config.thinking_level).endswith("MEDIUM")

    class Always503Models:
        def generate_content(self, **_kwargs):
            fake_resp = SimpleNamespace(
                headers={"x-request-id": "req-abc-123"}, status_code=503, text="busy"
            )
            raise errors.APIError(
                503,
                {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}},
                fake_resp,
            )

    err_eval = GeminiEvaluator(
        max_retries=2, retry_backoff_seconds=0.0, client=SimpleNamespace(models=Always503Models())
    )
    err_res = err_eval.infer(task)
    assert err_res.raw_text is None
    assert err_res.attempts == 2
    assert len(err_res.attempt_latencies_ms) == 2
    assert err_res.http_status == 503
    assert err_res.request_id == "req-abc-123"
    assert err_res.error_body["error"]["status"] == "UNAVAILABLE"


def test_scoring_reports_inference_unavailable_when_evaluated_is_zero() -> None:
    gt = [
        {"id": "1", "task_type": "shortest_route", "difficulty": 1, "answer": 2},
        {"id": "2", "task_type": "blocked_door", "difficulty": 1, "answer": "No"},
    ]
    preds = [
        {"task_id": "1", "parsed_answer": None, "parse_ok": False, "inference_error": "503", "latency_ms": 100.0},
        {"task_id": "2", "parsed_answer": None, "parse_ok": False, "inference_error": "504", "latency_ms": 200.0},
    ]
    summary = score_predictions(gt, preds)
    overall = summary["overall"]
    assert overall["status"] == "inference_unavailable"
    assert overall["evaluated"] == 0
    assert overall["accuracy"] is None
    assert overall["accuracy_over_parsed"] is None
    assert overall["wilson_ci_95"] is None


def test_scoring_separates_errors_parse_failures_and_computes_ci() -> None:
    gt = [
        {"id": "1", "task_type": "blocked_door", "difficulty": 1, "answer": "Yes"},
        {"id": "2", "task_type": "blocked_door", "difficulty": 1, "answer": "No"},
        {"id": "3", "task_type": "blocked_door", "difficulty": 2, "answer": "Yes"},
        {"id": "4", "task_type": "blocked_door", "difficulty": 2, "answer": "No"},
        {"id": "5", "task_type": "blocked_door", "difficulty": 3, "answer": "Yes"},
    ]
    preds = [
        {"task_id": "1", "parsed_answer": "Yes", "parse_ok": True, "inference_error": None, "latency_ms": 100.0},
        {"task_id": "2", "parsed_answer": "Yes", "parse_ok": True, "inference_error": None, "latency_ms": 120.0},
        {"task_id": "3", "parsed_answer": None, "parse_ok": False, "inference_error": None, "latency_ms": 110.0},
        {"task_id": "4", "parsed_answer": None, "parse_ok": False, "inference_error": "Timeout", "latency_ms": 5000.0},
    ]
    summary = score_predictions(gt, preds)
    overall = summary["overall"]
    assert overall["status"] == "partial"
    assert overall["total"] == 5
    assert overall["evaluated"] == 3
    assert overall["completed"] == 2
    assert overall["coverage"] == 0.6
    assert overall["correct"] == 1
    assert overall["parse_failures"] == 1
    assert overall["inference_errors"] == 1
    assert overall["not_attempted"] == 1
    assert overall["accuracy"] == round(1 / 3, 4)
    assert overall["accuracy_over_planned"] == 0.2
    assert overall["accuracy_over_parsed"] == 0.5
    assert overall["wilson_ci_95"] == list(wilson_ci(1, 3))
    assert [r["state"] for r in summary["records"]] == [
        "completed",
        "completed",
        "parse_failure",
        "inference_failure",
        "not_attempted",
    ]
    assert summary["by_task_type"]["blocked_door"]["majority_baseline"]["accuracy"] == 0.6


def test_run_evaluation_resumable_with_mock_evaluator(tmp_path: Path) -> None:
    class CountingEvaluator:
        def __init__(self) -> None:
            self.calls = 0

        def infer(self, task: BlindedTask) -> InferenceResult:
            self.calls += 1
            return InferenceResult(raw_text="2", latency_ms=12.5, attempts=1, error=None)

    out_dir = tmp_path / "results"
    ev = CountingEvaluator()
    summary1 = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=out_dir,
        limit=4,
        evaluator=ev,  # type: ignore[arg-type]
    )
    assert ev.calls == 4
    assert summary1["overall"]["total"] == 4
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "predictions.jsonl").exists()
    assert (out_dir / "run_manifest.json").exists()

    # Second run should hit cache for all 4 tasks and make 0 calls.
    summary2 = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=out_dir,
        limit=4,
        evaluator=ev,  # type: ignore[arg-type]
    )
    assert ev.calls == 4
    assert summary2["overall"]["correct"] == summary1["overall"]["correct"]


def test_one_per_type_selects_six_distinct_task_types(tmp_path: Path) -> None:
    class CountingEvaluator:
        def __init__(self) -> None:
            self.seen_types: list[str] = []

        def infer(self, task: BlindedTask) -> InferenceResult:
            self.seen_types.append(task.task_type)
            return InferenceResult(
                raw_text="2",
                latency_ms=10.0,
                attempts=1,
                model_version="gemini-3.8-flash",
                prompt_tokens=100,
                candidates_tokens=5,
                total_tokens=105,
            )

    ev = CountingEvaluator()
    summary = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=tmp_path / "smoke",
        one_per_type=True,
        evaluator=ev,  # type: ignore[arg-type]
    )
    assert len(ev.seen_types) == 6
    assert len(set(ev.seen_types)) == 6
    assert summary["run_manifest"]["model"] == "gemini-3.8-flash"
    assert summary["usage"]["total_tokens"] == 630


def test_openrouter_text_and_multimodal_payload_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import json
    import httpx
    from eval.clients import OpenRouterEvaluator
    from eval.core import SYSTEM_INSTRUCTION

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret-never-log")
    captured: list[dict] = []

    def fake_post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
        captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return httpx.Response(
            200,
            headers={"x-request-id": "hdr-req-1"},
            json={
                "id": "gen-or-123",
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "provider": "Nvidia",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "4"}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 3,
                    "total_tokens": 123,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    ev = OpenRouterEvaluator(max_retries=0, http_post=fake_post)
    text_res = ev.infer_text("Reply with 4.")
    assert text_res.error is None
    assert text_res.raw_text == "4"
    assert text_res.attempts == 1
    assert text_res.request_id == "gen-or-123"
    assert text_res.provider == "Nvidia"
    assert text_res.finish_reason == "stop"
    assert text_res.model_version == "nvidia/nemotron-3.5-super-vl:free"
    assert text_res.thoughts_tokens == 0
    assert text_res.total_tokens == 123
    assert captured[0]["json"]["max_tokens"] == 2048
    assert captured[0]["json"]["reasoning"] == {"enabled": False}
    assert captured[0]["json"]["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}

    img = tmp_path / "plan.png"
    raw_png = b"\x89PNG\r\n\x1a\nfake-bytes"
    img.write_bytes(raw_png)
    task = BlindedTask(
        id="fp-route-0001",
        task_type="shortest_route",
        difficulty=1,
        image_path=img,
        image_sha256="0" * 64,
        question="What is the minimum number of doors?",
        answer_type="int",
    )
    mm_res = ev.infer(task)
    assert mm_res.error is None
    mm_payload = captured[1]["json"]
    user_parts = mm_payload["messages"][1]["content"]
    assert user_parts[0]["type"] == "text"
    assert user_parts[0]["text"] == "What is the minimum number of doors?"
    assert user_parts[1]["type"] == "image_url"
    expected_b64 = base64.b64encode(raw_png).decode("ascii")
    assert user_parts[1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"
    serialized = json.dumps(mm_payload)
    assert "spec" not in serialized
    assert "sk-or-test-secret-never-log" not in serialized


def test_openrouter_http_error_and_provider_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from eval.clients import OpenRouterEvaluator

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")

    def err_post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"x-request-id": "err-req-429"},
            json={"error": {"message": "Rate limit exceeded", "code": 429}},
        )

    ev = OpenRouterEvaluator(max_retries=1, http_post=err_post)
    res = ev.infer_text("Reply with 4.")
    assert res.raw_text is None
    assert res.http_status == 429
    assert res.request_id == "err-req-429"
    assert res.error_body["error"]["code"] == 429

    k_gem = make_cache_key(
        task_id="t1",
        image_sha256="abc",
        prompt_hash="p1",
        model="m",
        provider="gemini",
        thinking_level="MEDIUM",
        max_output_tokens=4096,
    )
    k_or = make_cache_key(
        task_id="t1",
        image_sha256="abc",
        prompt_hash="p1",
        model="m",
        provider="openrouter",
        thinking_level=None,
        max_output_tokens=1024,
    )
    assert k_gem != k_or

    dry = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=tmp_path / "or_dry",
        provider="openrouter",
        one_per_type=True,
        dry_run=True,
    )
    assert dry["provider"] == "openrouter"
    assert dry["model"] == "nvidia/nemotron-3.5-super-vl:free"
    assert dry["tasks_loaded"] == 6


def test_openrouter_empty_content_classifications_and_telemetry_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import httpx
    from eval.clients import OpenRouterEvaluator

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")

    def make_post(finish_reason: str, reasoning: str | None):
        def _post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
            msg: dict = {"role": "assistant", "content": ""}
            if reasoning is not None:
                msg["reasoning"] = reasoning
            return httpx.Response(
                200,
                json={
                    "id": "gen-empty-1",
                    "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                    "provider": "Nvidia",
                    "choices": [{"finish_reason": finish_reason, "message": msg}],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 1024,
                        "total_tokens": 1524,
                        "completion_tokens_details": {"reasoning_tokens": 1024},
                    },
                },
            )
        return _post

    ev_trunc = OpenRouterEvaluator(
        max_retries=1,
        http_post=make_post("length", "SECRET_PRIVATE_REASONING_TRACE"),
    )
    res_trunc = ev_trunc.infer_text("Reply with 4.")
    assert res_trunc.http_status == 200
    assert res_trunc.request_id == "gen-empty-1"
    assert res_trunc.provider == "Nvidia"
    assert res_trunc.total_tokens == 1524
    assert res_trunc.thoughts_tokens == 1024
    assert res_trunc.finish_reason == "length"
    assert res_trunc.has_reasoning is True
    assert "truncated_reasoning_only" in (res_trunc.error or "")
    assert "SECRET_PRIVATE_REASONING_TRACE" not in json.dumps(res_trunc.response_structure)
    assert "SECRET_PRIVATE_REASONING_TRACE" not in json.dumps(res_trunc.error_body)

    ev_gen_empty = OpenRouterEvaluator(max_retries=1, http_post=make_post("stop", None))
    res_empty = ev_gen_empty.infer_text("Reply with 4.")
    assert res_empty.has_reasoning is False
    assert "genuinely_empty_response" in (res_empty.error or "")


def test_question_only_condition_and_stratified_18(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from eval.clients import OpenRouterEvaluator

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    captured_payloads: list[dict] = []

    def ok_post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
        captured_payloads.append(json)
        return httpx.Response(
            200,
            json={
                "id": "gen-1",
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "provider": "Nvidia",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "2"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52},
            },
        )

    ev = OpenRouterEvaluator(max_retries=0, http_post=ok_post)
    summary_qo = run_evaluation(
        dataset_dir="tasks/pilot_v2",
        output_dir=tmp_path / "qo",
        provider="openrouter",
        condition="question_only",
        stratified_18=True,
        evaluator=ev,
    )
    assert summary_qo["overall"]["total"] == 18
    assert len(summary_qo["by_cell"]) == 18
    assert summary_qo["run_manifest"]["condition"] == "question_only"
    assert summary_qo["run_manifest"]["stratified_18"] is True
    assert len(captured_payloads) == 18
    assert all(
        all(part["type"] == "text" for part in p["messages"][1]["content"])
        for p in captured_payloads
    )

    k_img = make_cache_key(
        task_id="fp-route-0001",
        image_sha256="abc",
        prompt_hash="p1",
        model="nvidia/nemotron-3.5-super-vl:free",
        provider="openrouter",
        condition="image_question",
        reasoning_enabled=False,
        max_output_tokens=2048,
    )
    k_qo = make_cache_key(
        task_id="fp-route-0001",
        image_sha256="abc",
        prompt_hash="p1",
        model="nvidia/nemotron-3.5-super-vl:free",
        provider="openrouter",
        condition="question_only",
        reasoning_enabled=False,
        max_output_tokens=2048,
    )
    assert k_img != k_qo


def test_select_stratified_18_v2_is_deterministic_and_class_diverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from eval.clients import OpenRouterEvaluator
    from eval.core import SYSTEM_INSTRUCTION
    from eval.core import select_stratified_18_v2

    sel1 = select_stratified_18_v2("tasks/pilot_v2", seed=20261125)
    sel2 = select_stratified_18_v2("tasks/pilot_v2", seed=20261125)
    assert sel1 == sel2
    assert sel1["task_count"] == 18
    assert len(set(sel1["task_ids"])) == 18

    items = sel1["selections"]
    assert {(s["task_type"], s["difficulty"]) for s in items} == {
        (tt, d)
        for tt in (
            "shortest_route",
            "blocked_door",
            "critical_door",
            "reachable_rooms",
            "one_way_doors",
            "multi_floor",
        )
        for d in (1, 2, 3)
    }

    blocked_answers = {s["ground_truth_answer"] for s in items if s["task_type"] == "blocked_door"}
    assert blocked_answers == {"Yes", "No"}

    oneway_classes = {s["ground_truth_class"] for s in items if s["task_type"] == "one_way_doors"}
    assert oneway_classes == {"finite_route", "unreachable (-1)"}

    crit_classes = {s["ground_truth_class"] for s in items if s["task_type"] == "critical_door"}
    assert "label" in crit_classes
    assert "count_0" in crit_classes or "count_nonzero" in crit_classes

    for num_tt in ("shortest_route", "reachable_rooms", "multi_floor"):
        vals = [s["ground_truth_answer"] for s in items if s["task_type"] == num_tt]
        assert len(set(vals)) == 3

    # Verify paired conditions send identical system instruction & question text,
    # while question_only omits image_url payloads.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    seen_payloads: dict[str, list[dict]] = {"image_question": [], "question_only": []}

    for cond in ("image_question", "question_only"):
        def _post(url: str, *, headers: dict, json: dict, timeout: float, _c=cond) -> httpx.Response:
            seen_payloads[_c].append(json)
            return httpx.Response(
                200,
                json={
                    "id": "gen-1",
                    "model": "nvidia/nemotron-3.5-super-vl:free",
                    "provider": "Nvidia",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "2"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52},
                },
            )

        ev = OpenRouterEvaluator(max_retries=0, http_post=_post)
        run_evaluation(
            dataset_dir="tasks/pilot_v2",
            output_dir=tmp_path / cond,
            provider="openrouter",
            condition=cond,
            task_ids=sel1["task_ids"][:2],
            evaluator=ev,
        )

    for p_img, p_qo in zip(seen_payloads["image_question"], seen_payloads["question_only"]):
        assert p_img["messages"][0] == p_qo["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
        assert p_img["messages"][1]["content"][0] == p_qo["messages"][1]["content"][0]
        assert any(part["type"] == "image_url" for part in p_img["messages"][1]["content"])
        assert all(part["type"] == "text" for part in p_qo["messages"][1]["content"])


def test_validate_local_ollama_url_rejects_remote_or_cloud_endpoints() -> None:
    from eval.clients import validate_local_ollama_url

    assert validate_local_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_local_ollama_url("http://localhost:11434") == "http://localhost:11434"
    for bad in ("https://ollama.com", "https://api.example.com:11434", "http://192.168.1.50:11434"):
        with pytest.raises(ValueError, match="local"):
            validate_local_ollama_url(bad)


def test_ollama_evaluator_payload_digest_cache_and_thinking(tmp_path: Path) -> None:
    import json
    import httpx
    from eval.clients import OllamaEvaluator
    from eval.core import SYSTEM_INSTRUCTION

    calls = {"tags": 0, "ps": 0, "chat": 0}
    captured: list[dict] = []

    def fake_get(url: str, *, timeout: float) -> httpx.Response:
        if url.endswith("/api/version"):
            return httpx.Response(200, json={"version": "0.40.18"})
        if url.endswith("/api/tags"):
            calls["tags"] += 1
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:4b-thinking", "digest": "a1b29c246319abcd"}]})
        if url.endswith("/api/ps"):
            calls["ps"] += 1
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    def fake_post(url: str, *, json: dict, timeout: float) -> httpx.Response:
        if url.endswith("/api/show"):
            return httpx.Response(200, json={"details": {"quantization_level": "Q4_K_M"}})
        calls["chat"] += 1
        captured.append(json)
        return httpx.Response(
            200,
            json={
                "created_at": "2026-11-27T06:00:00Z",
                "done_reason": "stop",
                "prompt_eval_count": 640,
                "eval_count": 25,
                "message": {"role": "assistant", "thinking": "PRIVATE_COT_SECRET", "content": "Final Answer: 5"},
            },
        )

    task = load_blinded_tasks("tasks/pilot_v2")[0]
    ev = OllamaEvaluator(
        model="qwen3-vl:4b-thinking",
        think=True,
        num_ctx=8192,
        max_tokens=3072,
        collect_ps_every_call=False,
        http_post=fake_post,
        http_get=fake_get,
    )
    for _ in range(2):
        res = ev.infer(task)
        assert res.error is None
    assert calls == {"tags": 1, "ps": 1, "chat": 2}
    assert res.raw_text == "Final Answer: 5"
    assert res.model_version == "qwen3-vl:4b-thinking@a1b29c246319"
    assert res.has_reasoning is True
    assert captured[0]["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
    assert "PRIVATE_COT_SECRET" not in json.dumps(res.response_structure)

