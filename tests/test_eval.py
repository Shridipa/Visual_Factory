from __future__ import annotations

import base64
import csv
import io
import json
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors
from PIL import Image, ImageDraw

from eval.benchmark import build_stratified_selections, generate_m4_analysis, run_demo
from eval.clients import (
    GeminiEvaluator,
    InferenceResult,
    OllamaEvaluator,
    OpenRouterEvaluator,
    PredictionCache,
    make_cache_key,
    validate_local_ollama_url,
)
from eval.core import (
    SYSTEM_INSTRUCTION,
    BlindedTask,
    load_blinded_tasks,
    load_jsonl,
    parse_answer,
    score_predictions,
    select_stratified_18_v2,
    wilson_ci,
)
from eval.m311 import (
    CanonicalGraph,
    assemble_and_validate_m311_panels,
    canonicalize_scene_spec,
    compute_strict_answer_correctness,
    compute_unconditional_oneway_stats,
    dispatch_solver_with_integrity_gate,
    extract_doorway_channels_from_panel,
    extract_panel_rois_m38b,
    parse_query_from_question,
    parse_separated_doorway_observations,
    run_m311_dataset_eval,
    score_graph_perception,
    segment_floor_panels,
    solve_from_extracted_graph,
    validate_graph_dict_strict,
)
from eval.run_eval import _select_stratified_18, run_evaluation
from factory.dataset import build_task, load_tasks
from factory.difficulty import load_difficulty_config
from factory.render import (
    compute_door_badge_layout,
    door_symbol_info,
    floor_offsets,
    verify_rendered_evidence,
)
from factory.solvers import solve as solve_primary
from factory.solvers_alt import solve as solve_alternative
from factory.spec import TASK_TYPES
from factory.validate_ml import validate_task

PILOT_V2_DIR = Path("tasks/pilot_v2")


def test_blinded_task_never_exposes_ground_truth_fields() -> None:
    forbidden = {"answer", "spec", "query", "validation", "knobs", "answer_semantics"}
    assert {f.name for f in fields(BlindedTask)}.isdisjoint(forbidden)


def test_load_blinded_tasks_from_frozen_pilot() -> None:
    tasks = load_blinded_tasks(PILOT_V2_DIR)
    assert len(tasks) == 180
    assert all(task.image_path.exists() and task.question.strip() for task in tasks)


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
    assert res.parse_ok is True and res.parsed == expected


def test_parse_yes_no_and_door_labels() -> None:
    yn = parse_answer("Answer: no", "str", "blocked_door")
    door = parse_answer("The critical bridge is Door d5.", "str", "critical_door")
    assert yn.parse_ok is True and yn.parsed == "No"
    assert door.parse_ok is True and door.parsed == "D5"


def test_parse_failures_are_separated_from_wrong_answers() -> None:
    empty = parse_answer("   ", "int", "shortest_route")
    bad_int = parse_answer("I cannot see the exit.", "int", "shortest_route")
    bad_door = parse_answer("There is no door.", "str", "critical_door")
    assert (empty.parse_ok, empty.error) == (False, "empty_response")
    assert (bad_int.parse_ok, bad_int.error) == (False, "no_integer_found")
    assert (bad_door.parse_ok, bad_door.error) == (False, "no_door_label_found")


def test_prediction_cache_skips_hits_and_retries_errors(tmp_path: Path) -> None:
    cache_file = tmp_path / "predictions.jsonl"
    cache = PredictionCache(cache_file)
    k_ok = make_cache_key(task_id="t1", image_sha256="abc", prompt_hash="p1", model="gemini-3.8-flash", thinking_level="MEDIUM", max_output_tokens=4096)
    k_diff = make_cache_key(task_id="t1", image_sha256="abc", prompt_hash="p1", model="gemini-3.8-flash", thinking_level="HIGH", max_output_tokens=4096)
    k_err = make_cache_key(task_id="t2", image_sha256="def", prompt_hash="p2", model="gemini-3.8-flash", thinking_level="MEDIUM", max_output_tokens=4096)
    assert k_ok != k_diff
    cache.put({"cache_key": k_ok, "task_id": "t1", "inference_error": None, "parsed_answer": 3})
    cache.put({"cache_key": k_err, "task_id": "t2", "inference_error": "TimeoutError"})
    reloaded = PredictionCache(cache_file)
    assert reloaded.get(k_ok) is not None
    assert reloaded.get(k_err) is None


def test_gemini_evaluator_uses_thinking_level_and_preserves_error_telemetry(tmp_path: Path) -> None:
    img = tmp_path / "plan.png"
    img.write_bytes(b"fake-png-bytes")
    task = BlindedTask(id="fp-test-1", task_type="shortest_route", difficulty=1, image_path=img, image_sha256="0" * 64, question="What is the minimum number of doors?", answer_type="int")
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

    res = GeminiEvaluator(max_retries=2, retry_backoff_seconds=0.0, client=SimpleNamespace(models=FlakyModels())).infer(task)
    assert res.error is None and res.raw_text == "4" and res.attempts == 2 and len(res.attempt_latencies_ms) == 2
    assert captured_configs[0].temperature is None
    assert captured_configs[0].max_output_tokens == 4096
    assert str(captured_configs[0].thinking_config.thinking_level).endswith("MEDIUM")

    class Always503Models:
        def generate_content(self, **_kwargs):
            fake_resp = SimpleNamespace(headers={"x-request-id": "req-abc-123"}, status_code=503, text="busy")
            raise errors.APIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}, fake_resp)

    err_res = GeminiEvaluator(max_retries=2, retry_backoff_seconds=0.0, client=SimpleNamespace(models=Always503Models())).infer(task)
    assert err_res.raw_text is None and err_res.attempts == 2 and len(err_res.attempt_latencies_ms) == 2
    assert err_res.http_status == 503 and err_res.request_id == "req-abc-123"
    assert err_res.error_body["error"]["status"] == "UNAVAILABLE"


def test_scoring_reports_inference_unavailable_when_evaluated_is_zero() -> None:
    gt = [{"id": "1", "task_type": "shortest_route", "difficulty": 1, "answer": 2}, {"id": "2", "task_type": "blocked_door", "difficulty": 1, "answer": "No"}]
    preds = [
        {"task_id": "1", "parsed_answer": None, "parse_ok": False, "inference_error": "503", "latency_ms": 100.0},
        {"task_id": "2", "parsed_answer": None, "parse_ok": False, "inference_error": "504", "latency_ms": 200.0},
    ]
    overall = score_predictions(gt, preds)["overall"]
    assert overall["status"] == "inference_unavailable" and overall["evaluated"] == 0
    assert overall["accuracy"] is None and overall["accuracy_over_parsed"] is None and overall["wilson_ci_95"] is None


def test_scoring_separates_errors_parse_failures_and_computes_ci() -> None:
    gt = [{"id": str(i + 1), "task_type": "blocked_door", "difficulty": min(3, i // 2 + 1), "answer": "Yes" if i % 2 == 0 else "No"} for i in range(5)]
    preds = [
        {"task_id": "1", "parsed_answer": "Yes", "parse_ok": True, "inference_error": None, "latency_ms": 100.0},
        {"task_id": "2", "parsed_answer": "Yes", "parse_ok": True, "inference_error": None, "latency_ms": 120.0},
        {"task_id": "3", "parsed_answer": None, "parse_ok": False, "inference_error": None, "latency_ms": 110.0},
        {"task_id": "4", "parsed_answer": None, "parse_ok": False, "inference_error": "Timeout", "latency_ms": 5000.0},
    ]
    summary = score_predictions(gt, preds)
    overall = summary["overall"]
    assert (overall["status"], overall["total"], overall["evaluated"], overall["completed"], overall["coverage"]) == ("partial", 5, 3, 2, 0.6)
    assert (overall["correct"], overall["parse_failures"], overall["inference_errors"], overall["not_attempted"]) == (1, 1, 1, 1)
    assert overall["accuracy"] == round(1 / 3, 4) and overall["accuracy_over_planned"] == 0.2 and overall["accuracy_over_parsed"] == 0.5
    assert overall["wilson_ci_95"] == list(wilson_ci(1, 3))
    assert [r["state"] for r in summary["records"]] == ["completed", "completed", "parse_failure", "inference_failure", "not_attempted"]
    assert summary["by_task_type"]["blocked_door"]["majority_baseline"]["accuracy"] == 0.6


def test_run_evaluation_resumable_with_mock_evaluator(tmp_path: Path) -> None:
    class CountingEvaluator:
        def __init__(self) -> None:
            self.calls = 0

        def infer(self, task: BlindedTask) -> InferenceResult:
            self.calls += 1
            return InferenceResult(raw_text="2", latency_ms=12.5, attempts=1, error=None)

    out_dir = tmp_path / "results"
    ev: Any = CountingEvaluator()
    s1 = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=out_dir, limit=4, evaluator=ev)
    assert ev.calls == 4 and s1["overall"]["total"] == 4
    assert all((out_dir / f).exists() for f in ("summary.json", "predictions.jsonl", "run_manifest.json"))
    s2 = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=out_dir, limit=4, evaluator=ev)
    assert ev.calls == 4 and s2["overall"]["correct"] == s1["overall"]["correct"]


def test_one_per_type_selects_six_distinct_task_types(tmp_path: Path) -> None:
    class CountingEvaluator:
        def __init__(self) -> None:
            self.seen_types: list[str] = []

        def infer(self, task: BlindedTask) -> InferenceResult:
            self.seen_types.append(task.task_type)
            return InferenceResult(raw_text="2", latency_ms=10.0, attempts=1, model_version="gemini-3.8-flash", prompt_tokens=100, candidates_tokens=5, total_tokens=105)

    ev: Any = CountingEvaluator()
    summary = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=tmp_path / "smoke", one_per_type=True, evaluator=ev)
    assert len(ev.seen_types) == len(set(ev.seen_types)) == 6
    assert summary["run_manifest"]["model"] == "gemini-3.8-flash" and summary["usage"]["total_tokens"] == 630


def test_openrouter_text_and_multimodal_payload_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret-never-log")
    captured: list[dict[str, Any]] = []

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
                "usage": {"prompt_tokens": 120, "completion_tokens": 3, "total_tokens": 123, "completion_tokens_details": {"reasoning_tokens": 0}},
            },
        )

    ev = OpenRouterEvaluator(max_retries=0, http_post=fake_post)
    text_res = ev.infer_text("Reply with 4.")
    assert text_res.error is None and text_res.raw_text == "4" and text_res.attempts == 1
    assert text_res.request_id == "gen-or-123" and text_res.provider == "Nvidia" and text_res.finish_reason == "stop"
    assert text_res.model_version == "nvidia/nemotron-3.5-super-vl:free" and text_res.thoughts_tokens == 0 and text_res.total_tokens == 123
    assert captured[0]["json"]["max_tokens"] == 2048 and captured[0]["json"]["reasoning"] == {"enabled": False}
    assert captured[0]["json"]["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}

    img = tmp_path / "plan.png"
    raw_png = b"\x89PNG\r\n\x1a\nfake-bytes"
    img.write_bytes(raw_png)
    task = BlindedTask(id="fp-route-0001", task_type="shortest_route", difficulty=1, image_path=img, image_sha256="0" * 64, question="What is the minimum number of doors?", answer_type="int")
    mm_res = ev.infer(task)
    assert mm_res.error is None
    user_parts = captured[1]["json"]["messages"][1]["content"]
    assert user_parts[0] == {"type": "text", "text": "What is the minimum number of doors?"}
    assert user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"] == f"data:image/png;base64,{base64.b64encode(raw_png).decode('ascii')}"
    serialized = json.dumps(captured[1]["json"])
    assert "spec" not in serialized and "sk-or-test-secret-never-log" not in serialized


def test_openrouter_http_error_and_provider_cache_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")

    def err_post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
        return httpx.Response(429, headers={"x-request-id": "err-req-429"}, json={"error": {"message": "Rate limit exceeded", "code": 429}})

    res = OpenRouterEvaluator(max_retries=1, http_post=err_post).infer_text("Reply with 4.")
    assert res.raw_text is None and res.http_status == 429 and res.request_id == "err-req-429" and res.error_body["error"]["code"] == 429

    k_gem = make_cache_key(task_id="t1", image_sha256="abc", prompt_hash="p1", model="m", provider="gemini", thinking_level="MEDIUM", max_output_tokens=4096)
    k_or = make_cache_key(task_id="t1", image_sha256="abc", prompt_hash="p1", model="m", provider="openrouter", thinking_level=None, max_output_tokens=1024)
    assert k_gem != k_or

    dry = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=tmp_path / "or_dry", provider="openrouter", one_per_type=True, dry_run=True)
    assert dry["provider"] == "openrouter" and dry["model"] == "nvidia/nemotron-3.5-super-vl:free" and dry["tasks_loaded"] == 6


def test_openrouter_empty_content_classifications_and_telemetry_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")

    def make_post(finish_reason: str, reasoning: str | None):
        def _post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
            msg: dict[str, Any] = {"role": "assistant", "content": ""}
            if reasoning is not None:
                msg["reasoning"] = reasoning
            return httpx.Response(
                200,
                json={
                    "id": "gen-empty-1",
                    "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                    "provider": "Nvidia",
                    "choices": [{"finish_reason": finish_reason, "message": msg}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 1024, "total_tokens": 1524, "completion_tokens_details": {"reasoning_tokens": 1024}},
                },
            )

        return _post

    res_trunc = OpenRouterEvaluator(max_retries=1, http_post=make_post("length", "SECRET_PRIVATE_REASONING_TRACE")).infer_text("Reply with 4.")
    assert (res_trunc.http_status, res_trunc.request_id, res_trunc.provider, res_trunc.total_tokens, res_trunc.thoughts_tokens, res_trunc.finish_reason, res_trunc.has_reasoning) == (200, "gen-empty-1", "Nvidia", 1524, 1024, "length", True)
    assert "truncated_reasoning_only" in (res_trunc.error or "")
    assert "SECRET_PRIVATE_REASONING_TRACE" not in json.dumps(res_trunc.response_structure)
    assert "SECRET_PRIVATE_REASONING_TRACE" not in json.dumps(res_trunc.error_body)

    res_empty = OpenRouterEvaluator(max_retries=1, http_post=make_post("stop", None)).infer_text("Reply with 4.")
    assert res_empty.has_reasoning is False and "genuinely_empty_response" in (res_empty.error or "")


def test_question_only_condition_and_stratified_18(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    captured_payloads: list[dict] = []

    def ok_post(url: str, *, headers: dict, json: dict, timeout: float) -> httpx.Response:
        captured_payloads.append(json)
        return httpx.Response(200, json={"id": "gen-1", "model": "nvidia/nemotron-3.5-super-vl:free", "provider": "Nvidia", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "2"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52}})

    ev = OpenRouterEvaluator(max_retries=0, http_post=ok_post)
    summary_qo = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=tmp_path / "qo", provider="openrouter", condition="question_only", stratified_18=True, evaluator=ev)
    assert summary_qo["overall"]["total"] == 18 and len(summary_qo["by_cell"]) == 18
    assert summary_qo["run_manifest"]["condition"] == "question_only" and summary_qo["run_manifest"]["stratified_18"] is True
    assert len(captured_payloads) == 18 and all(all(p["type"] == "text" for p in pay["messages"][1]["content"]) for pay in captured_payloads)

    k_img = make_cache_key(task_id="fp-route-0001", image_sha256="abc", prompt_hash="p1", model="nvidia/nemotron-3.5-super-vl:free", provider="openrouter", condition="image_question", reasoning_enabled=False, max_output_tokens=2048)
    k_qo = make_cache_key(task_id="fp-route-0001", image_sha256="abc", prompt_hash="p1", model="nvidia/nemotron-3.5-super-vl:free", provider="openrouter", condition="question_only", reasoning_enabled=False, max_output_tokens=2048)
    assert k_img != k_qo


def test_select_stratified_18_v2_is_deterministic_and_class_diverse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sel1 = select_stratified_18_v2(PILOT_V2_DIR, seed=20261125)
    sel2 = select_stratified_18_v2(PILOT_V2_DIR, seed=20261125)
    assert sel1 == sel2 and sel1["task_count"] == 18 and len(set(sel1["task_ids"])) == 18
    items = sel1["selections"]
    assert {(s["task_type"], s["difficulty"]) for s in items} == {(tt, d) for tt in TASK_TYPES for d in (1, 2, 3)}
    assert {s["ground_truth_answer"] for s in items if s["task_type"] == "blocked_door"} == {"Yes", "No"}
    assert {s["ground_truth_class"] for s in items if s["task_type"] == "one_way_doors"} == {"finite_route", "unreachable (-1)"}
    crit_classes = {s["ground_truth_class"] for s in items if s["task_type"] == "critical_door"}
    assert "label" in crit_classes and ("count_0" in crit_classes or "count_nonzero" in crit_classes)
    for num_tt in ("shortest_route", "reachable_rooms", "multi_floor"):
        assert len({s["ground_truth_answer"] for s in items if s["task_type"] == num_tt}) == 3

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    seen_payloads: dict[str, list[dict]] = {"image_question": [], "question_only": []}
    for cond in ("image_question", "question_only"):

        def _post(url: str, *, headers: dict, json: dict, timeout: float, _c: str = cond) -> httpx.Response:
            seen_payloads[_c].append(json)
            return httpx.Response(200, json={"id": "gen-1", "model": "nvidia/nemotron-3.5-super-vl:free", "provider": "Nvidia", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "2"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 2, "total_tokens": 52}})

        run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=tmp_path / cond, provider="openrouter", condition=cond, task_ids=sel1["task_ids"][:2], evaluator=OpenRouterEvaluator(max_retries=0, http_post=_post))

    for p_img, p_qo in zip(seen_payloads["image_question"], seen_payloads["question_only"]):
        assert p_img["messages"][0] == p_qo["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
        assert p_img["messages"][1]["content"][0] == p_qo["messages"][1]["content"][0]
        assert any(part["type"] == "image_url" for part in p_img["messages"][1]["content"])
        assert all(part["type"] == "text" for part in p_qo["messages"][1]["content"])


def test_validate_local_ollama_url_rejects_remote_or_cloud_endpoints() -> None:
    assert validate_local_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_local_ollama_url("http://localhost:11434") == "http://localhost:11434"
    for bad in ("https://ollama.com", "https://api.example.com:11434", "http://192.168.1.50:11434"):
        with pytest.raises(ValueError, match="local"):
            validate_local_ollama_url(bad)


def test_ollama_evaluator_payload_digest_cache_and_thinking(tmp_path: Path) -> None:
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
        return httpx.Response(200, json={"created_at": "2026-11-27T06:00:00Z", "done_reason": "stop", "prompt_eval_count": 640, "eval_count": 25, "message": {"role": "assistant", "thinking": "PRIVATE_COT_SECRET", "content": "Final Answer: 5"}})

    task = load_blinded_tasks(PILOT_V2_DIR)[0]
    ev = OllamaEvaluator(model="qwen3-vl:4b-thinking", think=True, num_ctx=8192, max_tokens=3072, collect_ps_every_call=False, http_post=fake_post, http_get=fake_get)
    res = ev.infer(task)
    res = ev.infer(task)
    assert res.error is None and calls == {"tags": 1, "ps": 1, "chat": 2}
    assert res.raw_text == "Final Answer: 5" and res.model_version == "qwen3-vl:4b-thinking@a1b29c246319" and res.has_reasoning is True
    assert captured[0]["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
    assert "PRIVATE_COT_SECRET" not in json.dumps(res.response_structure)


def _base_valid_graph_dict() -> dict[str, Any]:
    return {
        "floors": [{"floor_index": 0, "floor_label": "Floor 0"}],
        "rooms": [{"floor_index": 0, "room_label": "A"}, {"floor_index": 0, "room_label": "B"}],
        "doors": [{"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "both", "state": "open"}],
        "exits": [{"exit_id": "E1", "floor_index": 0, "room_label": "B", "state": "open"}],
        "stairs": [],
    }


def test_doorway_channel_separation_on_horizontal_d3_and_vertical_doors() -> None:
    tasks = {r["id"]: r for r in load_jsonl(PILOT_V2_DIR / "tasks.jsonl")}
    pan_crit = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-crit-0064"]["image"]))[0].image
    _, chs_crit = extract_doorway_channels_from_panel(pan_crit, floor_index=0)
    horiz_open = [c for c in chs_crit if c.geometry_orientation == "horizontal_wall" and c.visual_evidence["red_px"] == 0]
    assert len(chs_crit) >= 3 and horiz_open
    ch = horiz_open[0]
    assert ch.badge_crop.size != ch.blocked_crop.size and ch.visual_evidence["red_px"] == 0 and ch.visual_evidence["blue_px"] == 0
    hashes = ch.visual_evidence["crop_hashes"]
    assert len({hashes["badge_sha256"], hashes["blocked_sha256"], hashes["geometry_sha256"]}) >= 2

    pan_route = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-route-0011"]["image"]))[0].image
    _, chs_route = extract_doorway_channels_from_panel(pan_route, floor_index=0)
    vert_open = [c for c in chs_route if c.geometry_orientation == "vertical_wall" and c.visual_evidence["blue_px"] == 0]
    assert vert_open and vert_open[0].visual_evidence["red_px"] == 0

    pan_blk = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-route-0030"]["image"]))[0].image
    blk_chs = [c for c in extract_doorway_channels_from_panel(pan_blk, floor_index=0)[1] if c.visual_evidence["red_px"] > 100]
    assert blk_chs and blk_chs[0].visual_evidence["blocked_bg_px"] > 50

    pan_ow1 = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-oneway-0121"]["image"]))[0].image
    ow1 = [c for c in extract_doorway_channels_from_panel(pan_ow1, floor_index=0)[1] if c.visual_evidence["blue_px"] > 50]
    assert ow1 and ow1[0].visual_evidence["blue_side_a_px"] > 50 and ow1[0].visual_evidence["blue_side_b_px"] < 20
    assert parse_separated_doorway_observations(door_ch=ow1[0], badge_raw='{"door_id":"D2","uncertain":false}', blocked_raw='{"blocked_state":"open"}', arrow_raw='{"direction":"pointing_left"}', enforce_evidence_consistency=True)["direction_state"] == "b_to_a"

    pan_ow2 = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-oneway-0122"]["image"]))[0].image
    ow2 = [c for c in extract_doorway_channels_from_panel(pan_ow2, floor_index=0)[1] if c.visual_evidence["blue_px"] > 50]
    assert ow2 and ow2[0].visual_evidence["blue_side_b_px"] > 50 and ow2[0].visual_evidence["blue_side_a_px"] < 20
    assert parse_separated_doorway_observations(door_ch=ow2[0], badge_raw='{"door_id":"D1","uncertain":false}', blocked_raw='{"blocked_state":"open"}', arrow_raw='{"direction":"pointing_right"}', enforce_evidence_consistency=True)["direction_state"] == "a_to_b"

    pan_multi = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-multi-0178"]["image"]))[0].image
    chs_multi = extract_doorway_channels_from_panel(pan_multi, floor_index=0)[1]
    assert chs_multi and all(c.visual_evidence["blue_px"] == 0 for c in chs_multi)


def test_uncertain_observation_never_promoted_to_blocked_or_oneway() -> None:
    tasks = {r["id"]: r for r in load_jsonl(PILOT_V2_DIR / "tasks.jsonl")}
    pan = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-crit-0064"]["image"]))[0].image
    open_ch = next(c for c in extract_doorway_channels_from_panel(pan, floor_index=0)[1] if c.visual_evidence["red_px"] == 0 and c.visual_evidence["blue_px"] == 0)
    obs = parse_separated_doorway_observations(door_ch=open_ch, badge_raw='{"door_id":"D3","uncertain":false}', blocked_raw='{"blocked_state":"blocked"}', arrow_raw='{"direction":"pointing_right"}', enforce_evidence_consistency=True)
    assert (obs["door_id"], obs["blocked_state"], obs["direction_state"]) == ("D3", "uncertain", "uncertain")
    assert any("contradiction_blocked_vlm_with_red_px" in n for n in obs["visual_evidence"]["consistency_notes"])
    assert any("contradiction_oneway_vlm_with_blue_px" in n for n in obs["visual_evidence"]["consistency_notes"])


def test_structural_validation_blocks_all_invalid_graph_classes_and_allows_valid() -> None:
    valid_rep = validate_graph_dict_strict(_base_valid_graph_dict())
    assert valid_rep.can_solve is True
    called = {"count": 0}

    def spy_solver(g: CanonicalGraph, tt: str, q: str) -> tuple[int, bool, None]:
        called["count"] += 1
        return 1, True, None

    res_ok = dispatch_solver_with_integrity_gate(valid_rep, task_type="shortest_route", question="What is the minimum number of doors from Room A to Exit E1?", solver_fn=spy_solver)
    assert res_ok["solver_executed"] is True and called["count"] == 1
    assert compute_strict_answer_correctness(report=valid_rep, dispatch_res=res_ok, gt_answer=1, answer_type="int")["strict_e2e_correct"] is True

    def _assert_blocked(raw: dict, expected_err: str) -> None:
        rep = validate_graph_dict_strict(raw)
        assert rep.can_solve is False and any(expected_err in e for e in rep.errors) and rep.debug_graph is not None
        prev = called["count"]
        res = dispatch_solver_with_integrity_gate(rep, task_type="shortest_route", question="What is the minimum number of doors from Room A to Exit E1?", solver_fn=spy_solver)
        assert called["count"] == prev and res["solver_executed"] is False and res["status"] == "invalid_graph_blocked"
        assert compute_strict_answer_correctness(report=rep, dispatch_res=res, gt_answer=1, answer_type="int")["strict_e2e_correct"] is False

    g1 = _base_valid_graph_dict()
    g1["doors"].append({"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "both", "state": "open"})
    _assert_blocked(g1, "duplicate_door_id:D1")

    g2 = _base_valid_graph_dict()
    g2["doors"][0]["room_b"] = "Z"
    _assert_blocked(g2, "unknown_door_room:D1:0:Z")

    g3 = _base_valid_graph_dict()
    g3["rooms"].append({"floor_index": 2, "room_label": "C"})
    _assert_blocked(g3, "missing_floor_ref_room:2:C")

    g4 = _base_valid_graph_dict()
    g4["floors"].append({"floor_index": 1, "floor_label": "Floor 1"})
    g4["rooms"].append({"floor_index": 1, "room_label": "C"})
    g4["stairs"] = [
        {"stair_id": "S1", "from_room": "B", "from_floor": 0, "to_room": "C", "to_floor": 1, "direction": "both", "state": "open"},
        {"stair_id": "S2", "from_room": "B", "from_floor": 0, "to_room": "C", "to_floor": 1, "direction": "both", "state": "open"},
    ]
    _assert_blocked(g4, "duplicate_stair_connection:S2")

    g5 = _base_valid_graph_dict()
    g5["doors"][0]["direction"] = "uncertain"
    _assert_blocked(g5, "uncertain_door_direction:D1:uncertain")

    g6 = _base_valid_graph_dict()
    g6["doors"][0]["room_b"] = "A"
    _assert_blocked(g6, "self_loop_door:D1:A")

    g7 = _base_valid_graph_dict()
    g7["exits"] = []
    _assert_blocked(g7, "missing_exits")

    g8 = _base_valid_graph_dict()
    g8["blocked_doors"] = ["D99"]
    _assert_blocked(g8, "invalid_blocked_door_ref:D99")

    res_bad_blk = dispatch_solver_with_integrity_gate(valid_rep, task_type="blocked_door", question="If Door D99 is blocked and cannot be used, can a person starting in Room A still reach Exit E1? Answer Yes or No.", solver_fn=spy_solver)
    assert res_bad_blk["solver_executed"] is False and res_bad_blk["status"] == "invalid_blocked_door_reference"


def test_assemble_m311_panels_duplicate_stair_same_floor_and_uncertain_blocked() -> None:
    panels = [
        {"floor_index": 0, "rooms": [{"cid": 1, "room_letter": "A"}, {"cid": 2, "room_letter": "B"}], "doors": [{"door_id": "D1", "c1": 1, "c2": 2, "blocked_state": "uncertain", "direction_state": "both", "parse_ok": True}], "exits": [{"cid": 2, "exit_id": "E1", "state": "open"}], "stairs": [{"cid": 1, "stair_id": "S1", "state": "open"}, {"cid": 2, "stair_id": "S1", "state": "open"}]},
        {"floor_index": 1, "rooms": [{"cid": 3, "room_letter": "C"}], "doors": [], "exits": [], "stairs": []},
    ]
    rep = assemble_and_validate_m311_panels(panels)
    assert rep.can_solve is False
    assert any("uncertain_door_state:D1:uncertain" in e for e in rep.errors)
    assert any("duplicate_stair_connector_same_floor:S1" in e for e in rep.errors)


def test_unconditional_oneway_metrics_and_confusion_matrix() -> None:
    gt = CanonicalGraph(
        floors={0: "Floor 0"},
        rooms={(0, "A"): "F0-A", (0, "B"): "F0-B", (0, "C"): "F0-C"},
        doors=[
            {"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "both", "state": "open"},
            {"door_id": "D2", "floor_index": 0, "room_a": "B", "room_b": "C", "direction": "a_to_b", "state": "open"},
            {"door_id": "D3", "floor_index": 0, "room_a": "A", "room_b": "C", "direction": "b_to_a", "state": "open"},
        ],
        exits=[{"exit_id": "E1", "room_label": "C", "floor_index": 0, "state": "open"}],
        stairs=[],
    )
    pred = CanonicalGraph(
        floors={0: "Floor 0"},
        rooms={(0, "A"): "F0-A", (0, "B"): "F0-B", (0, "C"): "F0-C"},
        doors=[
            {"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "a_to_b", "state": "open"},
            {"door_id": "D2", "floor_index": 0, "room_a": "B", "room_b": "C", "direction": "a_to_b", "state": "open"},
            {"door_id": "D3", "floor_index": 0, "room_a": "A", "room_b": "C", "direction": "both", "state": "open"},
        ],
        exits=[{"exit_id": "E1", "room_label": "C", "floor_index": 0, "state": "open"}],
        stairs=[],
    )
    ow = compute_unconditional_oneway_stats(pred, gt)
    assert (ow["tp"], ow["fp"], ow["fn"], ow["fp_on_bidirectional_doors"], ow["dropped_arrow"], ow["reversed"], ow["precision"], ow["recall"]) == (1, 1, 1, 1, 1, 0, 0.5, 0.5)
    assert ow["confusion_matrix"]["bidirectional"]["a_to_b"] == 1 and ow["confusion_matrix"]["a_to_b"]["a_to_b"] == 1 and ow["confusion_matrix"]["b_to_a"]["bidirectional"] == 1


def test_m311_end_to_end_pipeline_offline_smoke_and_blinded_contract(tmp_path: Path) -> None:
    state = {"room_idx": 0, "door_idx": 0}

    class FakeEv:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def infer_prompt(self, *, prompt_text: str, image_path: Path | None = None, image_bytes: bytes | None = None) -> InferenceResult:
            assert image_bytes is not None
            if self.kind == "room":
                state["room_idx"] += 1
                txt = json.dumps({"room_letter": chr(ord("A") + (state["room_idx"] - 1) % 26)})
            elif self.kind == "badge":
                state["door_idx"] += 1
                txt = json.dumps({"door_id": f"D{state['door_idx']}", "uncertain": False})
            elif self.kind == "blocked":
                txt = json.dumps({"blocked_state": "open"})
            elif self.kind == "arrow":
                txt = json.dumps({"direction": "none"})
            elif self.kind == "stair":
                txt = json.dumps({"stair_id": "S1", "state": "open"})
            else:
                state["room_idx"] = state["door_idx"] = 0
                txt = json.dumps({"exit_id": "E1", "state": "open"})
            return InferenceResult(raw_text=txt, latency_ms=1.0, attempts=1, prompt_tokens=10, candidates_tokens=5, total_tokens=15, response_structure={"ollama_telemetry": {"logprobs": [{"token": "x", "logprob": -0.05}]}})

    evs = {k: FakeEv(k) for k in ("room", "badge", "blocked", "arrow", "stair", "exit")}
    out = run_m311_dataset_eval(dataset_dir=PILOT_V2_DIR, pred_path=tmp_path / "preds.jsonl", evaluators=evs, max_tasks=2)
    assert (out["overall"]["total"], out["overall"]["structural_valid"], out["overall"]["solver_executed"]) == (2, 2, 2)
    saved_lines = (tmp_path / "preds.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved_lines) == 2
    d0 = json.loads(saved_lines[0])["panels"][0]["doors"][0]
    for req in ("door_id", "endpoint_a", "endpoint_b", "geometry_orientation", "blocked_state", "direction_state", "visual_evidence", "confidence"):
        assert req in d0
    assert d0["confidence"] is not None


def test_m311_deliverables_confirmation_uniqueness_and_frozen_integrity() -> None:
    res_dir = Path("results/m3_11")
    for name in (
        "M3_11_REPORT.md",
        "m311_summary.json",
        "m311_frozen_config.json",
        "doorway_roi_comparison.csv",
        "blocked_door_metrics.json",
        "oneway_metrics.json",
        "graph_validation_results.json",
        "repeatability_results.json",
        "per_task_breakdown.csv",
        "confirm_per_task_breakdown.csv",
        "predictions.jsonl",
        "confirm_predictions.jsonl",
    ):
        assert (res_dir / name).exists(), name
    assert (res_dir / "doorway_visual_atlas").is_dir() and len(list((res_dir / "doorway_visual_atlas").glob("*.png"))) >= 16
    s = json.loads((res_dir / "m311_summary.json").read_text(encoding="utf-8"))
    assert s["development"]["overall"]["strict_e2e_correct"] == 180 and s["development"]["overall"]["exact_graph_matches"] == 180
    assert s["confirmation"]["overall"]["total"] == 180 and s["datasets"]["confirmation"]["image_overlap_with_pilot_v2"] == 0 and s["datasets"]["confirmation"]["verify_ok"] is True


def test_question_parser_solver_and_roi_extractor_match_all_180_pilot_v2_tasks() -> None:
    tasks = load_jsonl(PILOT_V2_DIR / "tasks.jsonl")
    assert len(tasks) == 180
    for rec in tasks:
        parsed_q = parse_query_from_question(rec["task_type"], rec["question"])
        gt_q = rec["query"]
        assert parsed_q["start_room"] == gt_q["start_room"]
        for opt_k in ("exit_label", "door_id", "max_transitions", "mode"):
            if opt_k in gt_q:
                assert parsed_q[opt_k] == gt_q[opt_k]
        gt_graph = canonicalize_scene_spec(rec["spec"])
        pred, executable, err = solve_from_extracted_graph(gt_graph, rec["task_type"], rec["question"])
        assert executable is True, err
        assert pred == rec["answer"]
        assert score_graph_perception(gt_graph, gt_graph)["exact_graph_match"] is True
        crops = segment_floor_panels(Image.open(PILOT_V2_DIR / rec["image"]))
        assert len(crops) == len(rec["spec"]["floors"])
        tot_r = tot_d = tot_s = tot_e = 0
        for crop in crops:
            roi = extract_panel_rois_m38b(crop.image, floor_index=crop.floor_index)
            tot_r += len(roi.rooms)
            tot_d += len(roi.doors)
            tot_s += len(roi.stairs)
            tot_e += len(roi.exits)
        gt_r = len(rec["spec"]["rooms"])
        gt_d = sum(1 for d in rec["spec"]["doors"] if d["kind"] == "internal")
        gt_s = 2 * sum(1 for d in rec["spec"]["doors"] if d["kind"] == "stair")
        gt_e = sum(1 for d in rec["spec"]["doors"] if d["kind"] == "exit")
        assert (tot_r, tot_d, tot_s, tot_e) == (gt_r, gt_d, gt_s, gt_e)


def test_gemini_evaluator_passes_temperature_seed_and_optional_thinking(tmp_path: Path) -> None:
    img = tmp_path / "plan.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    task = BlindedTask(id="fp-test-temp", task_type="shortest_route", difficulty=1, image_path=img, image_sha256="0" * 64, question="What is the minimum number of doors?", answer_type="int")
    captured = []

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.append(kwargs["config"])
            return SimpleNamespace(text="3")

    res_det = GeminiEvaluator(model="gemini-3.8-flash", thinking_level="LOW", temperature=0.0, seed=42, client=SimpleNamespace(models=FakeModels())).infer(task)
    assert res_det.error is None and captured[0].temperature == 0.0 and captured[0].seed == 42 and str(captured[0].thinking_config.thinking_level).endswith("LOW")
    GeminiEvaluator(model="gemini-2.5-flash", thinking_level="NONE", temperature=0.0, seed=7, client=SimpleNamespace(models=FakeModels())).infer(task)
    assert captured[1].thinking_config is None and captured[1].temperature == 0.0 and captured[1].seed == 7


def test_openrouter_evaluator_includes_temperature_and_seed_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    p_default = OpenRouterEvaluator(max_retries=0).build_payload(prompt_text="Hi", image_bytes=None)
    assert "temperature" not in p_default and "seed" not in p_default
    p_det = OpenRouterEvaluator(temperature=0.0, seed=123, max_retries=0).build_payload(prompt_text="Hi", image_bytes=None)
    assert p_det["temperature"] == 0.0 and p_det["seed"] == 123


def test_run_evaluation_records_temperature_seed_and_isolates_run_tags(tmp_path: Path) -> None:
    class FakeEval:
        def __init__(self) -> None:
            self.calls = 0

        def infer(self, task: BlindedTask) -> InferenceResult:
            self.calls += 1
            return InferenceResult(raw_text="2", latency_ms=10.0, attempts=1)

    out_dir = tmp_path / "repeat"
    ev: Any = FakeEval()
    s1 = run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=out_dir, provider="ollama", model="qwen3-vl:4b-instruct", temperature=0.0, seed=42, run_tag="run1", limit=2, evaluator=ev)
    settings = s1["run_manifest"]["inference_settings"]
    assert ev.calls == 2 and settings["temperature"] == 0.0 and settings["seed"] == 42 and settings["run_tag"] == "run1"
    run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=out_dir, provider="ollama", model="qwen3-vl:4b-instruct", temperature=0.0, seed=42, run_tag="run1", limit=2, evaluator=ev)
    assert ev.calls == 2
    run_evaluation(dataset_dir=PILOT_V2_DIR, output_dir=out_dir, provider="ollama", model="qwen3-vl:4b-instruct", temperature=0.0, seed=42, run_tag="run2", limit=2, evaluator=ev)
    assert ev.calls == 4


def test_build_stratified_selections_balanced_and_deterministic(tmp_path: Path) -> None:
    p54_a, p18_a = build_stratified_selections("tasks/confirm_v1", tmp_path / "a", per_cell=3, seed=20261128)
    p54_b, p18_b = build_stratified_selections("tasks/confirm_v1", tmp_path / "b", per_cell=3, seed=20261128)
    assert p54_a.read_text(encoding="utf-8") == p54_b.read_text(encoding="utf-8")
    assert p18_a.read_text(encoding="utf-8") == p18_b.read_text(encoding="utf-8")
    sel54 = json.loads(p54_a.read_text(encoding="utf-8"))
    assert sel54["task_count"] == 54 and len(set(sel54["task_ids"])) == 54
    cell_counts: dict[tuple[str, int], int] = {}
    for item in sel54["selections"]:
        k = (item["task_type"], item["difficulty"])
        cell_counts[k] = cell_counts.get(k, 0) + 1
    assert len(cell_counts) == len(TASK_TYPES) * 3 and all(v == 3 for v in cell_counts.values())


def test_generate_m4_analysis_synthetic_end_to_end(tmp_path: Path) -> None:
    p54, _ = build_stratified_selections("tasks/confirm_v1", tmp_path, per_cell=3, seed=20261128)
    sel54 = json.loads(p54.read_text(encoding="utf-8"))
    gt_records = load_tasks("tasks/confirm_v1/tasks.jsonl")
    s18_ids = {t.id for t in _select_stratified_18(load_blinded_tasks("tasks/confirm_v1"))}
    gt18 = [r for r in gt_records if r["id"] in s18_ids]
    gt54 = [r for r in gt_records if r["id"] in set(sel54["task_ids"])]

    def _write_preds(arm: str, tasks: list[dict], correct_every: int, latency: float) -> None:
        d = tmp_path / arm
        d.mkdir(parents=True, exist_ok=True)
        with (d / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for r in tasks:
                num = int(str(r["id"]).rsplit("-", 1)[-1])
                ans = r["answer"] if num % correct_every == 0 else (-1 if r["answer_type"] == "int" else "Z9")
                handle.write(json.dumps({"cache_key": f"{arm}-{num}", "task_id": r["id"], "parsed_answer": ans, "parse_ok": True, "inference_error": None, "latency_ms": latency, "raw_response": str(ans), "usage": {"prompt_tokens": 100, "candidates_tokens": 2, "thoughts_tokens": 0, "total_tokens": 102}}) + "\n")

    _write_preds("qwen3_vl_4b_instruct_180_iq", gt_records, 4, 2000.0)
    _write_preds("qwen3_vl_4b_instruct_180_qo", gt_records, 6, 1500.0)
    _write_preds("qwen3_vl_4b_instruct_54_repeat", gt54, 4, 2000.0)
    _write_preds("gemini_2_5_flash_strat18", gt18, 3, 9000.0)
    _write_preds("gemini_3_5_flash_lite_strat18", gt18, 2, 5000.0)

    summary = generate_m4_analysis(dataset_dir="tasks/confirm_v1", m4_root=tmp_path, m311_breakdown="results/m3_11/confirm_per_task_breakdown.csv")
    for rel in ("analysis/m4_summary.json", "analysis/knob_sensitivity.csv", "analysis/failure_diagnosis_cases.csv", "analysis/failure_sample_60.csv", "M4_REPORT.md"):
        assert (tmp_path / rel).exists(), rel
    assert len(summary["figures"]) == 4 and all(Path(fig).exists() for fig in summary["figures"])
    assert summary["repeatability"]["qwen3-vl:4b-instruct"]["paired_tasks"] == 54 and summary["repeatability"]["qwen3-vl:4b-instruct"]["parsed_agreement"] == 1.0
    assert summary["total_diagnosed_failure_cases"] >= 50 and summary["failure_sample_60_count"] >= 50
    with (tmp_path / "analysis" / "failure_diagnosis_cases.csv").open("r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == summary["total_diagnosed_failure_cases"]


def test_run_demo_verifies_hashes_networkx_and_renders_figure(tmp_path: Path) -> None:
    fig_out = tmp_path / "fig5_case_studies.png"
    res = run_demo(dataset_dir="tasks/confirm_v1", m4_root="results/m4_multi_model", m311_csv="results/m3_11/confirm_per_task_breakdown.csv", render_figure=True, figure_out=fig_out)
    assert len(res["cases"]) == 3 and fig_out.exists()
    for case in res["cases"]:
        assert case["image_sha256_verified"] is True and case["solver_verified"] is True
        assert case["networkx_live_answer"] == case["ground_truth"]
        assert str(case["predictions"]["m311_decomposed"]) == str(case["ground_truth"])


def run_mutation_suite() -> dict[str, Any]:
    cfg = load_difficulty_config()
    rec, spec, payload = build_task(task_type="shortest_route", difficulty=1, seed=101, scene_id="fp-mut-base", difficulty_config=cfg)
    primary = solve_primary(spec, rec["task_type"], rec["query"])
    alt = solve_alternative(spec, rec["task_type"], rec["query"])

    m_solver = validate_task(spec=spec, task_type=rec["task_type"], query=rec["query"], question=rec["question"], primary=int(primary) + 1, alternative=alt, answer=rec["answer"], answer_type=rec["answer_type"], image_sha256=rec["image_sha256"], image_bytes=payload)
    m_leak = validate_task(spec=spec, task_type=rec["task_type"], query=rec["query"], question=f"{rec['question']} (Expected value: {rec['answer']})", primary=primary, alternative=alt, answer=rec["answer"], answer_type=rec["answer_type"], image_sha256=rec["image_sha256"], image_bytes=payload)

    with Image.open(io.BytesIO(payload)) as im:
        img_badge = im.convert("RGB")
    ox, oy = floor_offsets(spec)[0]
    bx0, by0, bx1, by1 = compute_door_badge_layout(spec)[0][next(d for d in spec.doors if d.kind == "internal").id].badge_box
    ImageDraw.Draw(img_badge).rectangle((bx0 + ox, by0 + oy, bx1 + ox, by1 + oy), fill=(255, 255, 255))
    ev_badge = verify_rendered_evidence(spec, img_badge, task_type=rec["task_type"], query=rec["query"])

    rec_blk, spec_blk, p_blk = build_task(task_type="shortest_route", difficulty=2, seed=202, scene_id="fp-mut-blk", difficulty_config=cfg)
    blk_door = next(d for d in spec_blk.doors if d.kind == "internal" and d.state == "blocked")
    with Image.open(io.BytesIO(p_blk)) as im:
        img_blk = im.convert("RGB")
    bx, by = floor_offsets(spec_blk)[blk_door.floor]
    gx0, gy0, gx1, gy1 = door_symbol_info(spec_blk)[blk_door.id].gap_box
    ImageDraw.Draw(img_blk).rectangle((gx0 + bx, gy0 + by, gx1 + bx, gy1 + by), fill=(255, 255, 255))
    ev_blk = verify_rendered_evidence(spec_blk, img_blk, task_type=rec_blk["task_type"], query=rec_blk["query"])

    rec_ow, spec_ow, p_ow = build_task(task_type="one_way_doors", difficulty=2, seed=303, scene_id="fp-mut-ow", difficulty_config=cfg)
    ow_door = next(d for d in spec_ow.doors if d.is_one_way)
    with Image.open(io.BytesIO(p_ow)) as im:
        img_ow = im.convert("RGB")
    ox_ow, oy_ow = floor_offsets(spec_ow)[ow_door.floor]
    probe = door_symbol_info(spec_ow)[ow_door.id].arrow_probe_dst
    assert probe is not None
    ImageDraw.Draw(img_ow).rectangle((probe[0] + ox_ow, probe[1] + oy_ow, probe[2] + ox_ow, probe[3] + oy_ow), fill=(255, 255, 255))
    ev_ow = verify_rendered_evidence(spec_ow, img_ow, task_type=rec_ow["task_type"], query=rec_ow["query"])

    base_panels: list[dict[str, Any]] = [{"floor_index": 0, "rooms": [{"cid": 0, "room_letter": "A"}, {"cid": 1, "room_letter": "B"}], "doors": [{"door_id": "D1", "endpoint_a": "A", "endpoint_b": "B", "blocked_state": "open", "direction_state": "both", "parse_ok": True}], "exits": [{"exit_id": "E1", "room_label": "B", "floor_index": 0, "state": "open"}], "stairs": []}]
    base_rep = assemble_and_validate_m311_panels(base_panels)
    base_disp = dispatch_solver_with_integrity_gate(base_rep, task_type="shortest_route", question="What is the minimum number of doors from Room A to Exit E1?")
    loop_panels = json.loads(json.dumps(base_panels))
    loop_panels[0]["doors"][0]["endpoint_b"] = "A"
    loop_rep = assemble_and_validate_m311_panels(loop_panels)
    loop_disp = dispatch_solver_with_integrity_gate(loop_rep, task_type="shortest_route", question="What is the minimum number of doors from Room A to Exit E1?")
    bad_ref_disp = dispatch_solver_with_integrity_gate(base_rep, task_type="blocked_door", question="If Door D99 is blocked, can a person in Room A reach Exit E1?")

    results = [
        {"mutant": "solver_disagreement", "killed": (not m_solver["passed"]) and any(c["name"] == "independent_solvers_agree" and not c["passed"] for c in m_solver["checks"])},
        {"mutant": "erased_door_badge", "killed": not ev_badge["passed"]},
        {"mutant": "erased_blocked_red_x", "killed": (not ev_blk["passed"]) and any("missing_blocked_indicator_pixels" in i for i in ev_blk["issues"])},
        {"mutant": "erased_oneway_arrow", "killed": (not ev_ow["passed"]) and any("missing_or_misdirected_one_way_arrow" in i for i in ev_ow["issues"])},
        {"mutant": "prompt_answer_leakage", "killed": (not m_leak["passed"]) and any(c["name"] == "no_answer_leakage" and not c["passed"] for c in m_leak["checks"])},
        {"mutant": "m311_corrupt_graph_and_ref", "killed": bool(base_rep.can_solve and base_disp["solver_executed"] and base_disp["answer"] == 2 and (not loop_rep.can_solve) and (not loop_disp["solver_executed"]) and loop_disp["answer"] is None and (not bad_ref_disp["solver_executed"]) and bad_ref_disp["status"] == "invalid_blocked_door_reference")},
    ]
    killed = sum(1 for r in results if r["killed"])
    return {"total_mutants": len(results), "killed": killed, "mutation_score": round(killed / len(results), 4), "results": results}


def test_mutation_suite_kills_all_injected_defects() -> None:
    report = run_mutation_suite()
    assert report["killed"] == report["total_mutants"] == 6, report


if __name__ == "__main__":
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    summary = run_mutation_suite()
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["killed"] == summary["total_mutants"] else 1)
