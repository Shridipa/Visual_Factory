from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from factory.dataset import load_tasks, verify_dataset

from .clients import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    VALID_THINKING_LEVELS,
    GeminiEvaluator,
    OllamaEvaluator,
    OpenRouterEvaluator,
    PredictionCache,
    make_cache_key,
)
from .core import (
    SYSTEM_INSTRUCTION,
    BlindedTask,
    load_blinded_tasks,
    parse_answer,
    prompt_sha256,
    score_predictions,
    sha256_file,
)

VALID_PROVIDERS = ("gemini", "openrouter", "ollama")
VALID_CONDITIONS = ("image_question", "question_only")
DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "openrouter": DEFAULT_OPENROUTER_MODEL, "ollama": "qwen3-vl:4b"}
DEFAULT_MAX_TOKENS = {"gemini": 4096, "openrouter": 2048, "ollama": 2048}


def _select_one_per_type(tasks: list[BlindedTask]) -> list[BlindedTask]:
    seen: set[str] = set()
    return [t for t in tasks if not (t.task_type in seen or seen.add(t.task_type))]  # type: ignore[func-returns-value]


def _select_stratified_18(tasks: list[BlindedTask]) -> list[BlindedTask]:
    seen: set[tuple[str, int]] = set()
    return [t for t in tasks if not ((t.task_type, t.difficulty) in seen or seen.add((t.task_type, t.difficulty)))]  # type: ignore[func-returns-value]


def _load_latest_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    latest: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("task_id"):
            latest[str(rec["task_id"])] = rec
    return list(latest.values())


def _aggregate_usage(records: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    for rec in records:
        usage = rec.get("usage") or {}
        for k in totals:
            if isinstance(usage.get(k), int):
                totals[k] += usage[k]
    return totals


def _build_client(provider: str, model: str, max_tokens: int, level: str | None, reasoning: bool | None, r_max: int | None, allow_fb: bool | None, ollama_think: bool | None, ollama_ctx: int | None, ollama_url: str, temp: float | None, seed: int | None, timeout: float, retries: int) -> Any:
    if provider == "openrouter":
        return OpenRouterEvaluator(model=model, max_tokens=max_tokens, temperature=temp, seed=seed, reasoning_enabled=reasoning, reasoning_max_tokens=r_max, provider_allow_fallbacks=allow_fb, timeout_seconds=timeout, max_retries=retries)
    if provider == "ollama":
        return OllamaEvaluator(model=model, think=ollama_think, num_ctx=ollama_ctx if ollama_ctx is not None else 8192, max_tokens=max_tokens, temperature=temp, seed=seed, timeout_seconds=timeout, max_retries=retries, base_url=ollama_url)
    return GeminiEvaluator(model=model, thinking_level=level, max_output_tokens=max_tokens, temperature=temp, seed=seed, timeout_seconds=timeout, max_retries=retries)


def run_evaluation(*, dataset_dir: str | Path, output_dir: str | Path, provider: str = "gemini", condition: str = "image_question", model: str | None = None, thinking_level: str | None = "MEDIUM", temperature: float | None = None, seed: int | None = None, run_tag: str | None = None, reasoning_enabled: bool | None = None, reasoning_max_tokens: int | None = None, provider_allow_fallbacks: bool | None = None, ollama_think: bool | None = None, ollama_num_ctx: int | None = None, ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL, max_output_tokens: int | None = None, timeout_seconds: float = 60.0, max_retries: int = 3, delay_seconds: float = 0.0, stop_on_rate_limit: bool = True, stop_on_http_statuses: tuple[int, ...] = (429,), limit: int | None = None, one_per_type: bool = False, stratified_18: bool = False, task_ids: list[str] | None = None, selection_meta: dict[str, Any] | None = None, dry_run: bool = False, score_only: bool = False, evaluator: Any | None = None) -> dict[str, Any]:
    norm = provider.lower()
    if norm not in VALID_PROVIDERS or condition not in VALID_CONDITIONS:
        raise ValueError(f"Invalid provider={provider!r} or condition={condition!r}")
    res_model = model or DEFAULT_MODELS[norm]
    res_max = max_output_tokens if max_output_tokens is not None else DEFAULT_MAX_TOKENS[norm]
    lvl: str | None = thinking_level.upper() if norm == "gemini" and thinking_level and thinking_level.upper() != "NONE" else None
    if lvl is not None and lvl not in VALID_THINKING_LEVELS:
        raise ValueError(f"Invalid thinking_level {thinking_level!r}")
    rsn = (False if reasoning_enabled is None else reasoning_enabled) if norm == "openrouter" else (ollama_think if norm == "ollama" else None)
    extra = []
    if norm == "openrouter" and provider_allow_fallbacks is not None:
        extra.append(f"allow_fallbacks={str(provider_allow_fallbacks).lower()}")
    if norm == "ollama":
        extra.append(f"think={rsn}|num_ctx={ollama_num_ctx or 8192}")
    for tag, val in (("temp", temperature), ("seed", seed), ("run_tag", run_tag)):
        if val is not None:
            extra.append(f"{tag}={val}")
    extra_cfg = "|".join(extra) if extra else None
    ds_path, out_path = Path(dataset_dir), Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ver = verify_dataset(ds_path)
    if not ver.get("ok"):
        raise RuntimeError(f"Dataset verification failed: {ver.get('problems')}")
    tasks = load_blinded_tasks(ds_path)
    if task_ids is not None:
        by_id = {t.id: t for t in tasks}
        tasks = [by_id[tid] for tid in task_ids]
    elif stratified_18:
        tasks = _select_stratified_18(tasks)
    elif one_per_type:
        tasks = _select_one_per_type(tasks)
    tasks = tasks[:limit] if limit is not None else tasks
    cache_path = out_path / "predictions.jsonl"
    cache = PredictionCache(cache_path)
    inf_cfg: dict[str, Any] = {"max_output_tokens": res_max, "timeout_seconds": timeout_seconds, "max_retries": max_retries}
    if lvl is not None:
        inf_cfg["thinking_level"] = lvl
    if norm == "openrouter" and rsn is not None:
        inf_cfg["reasoning"] = {"enabled": rsn, **({"max_tokens": reasoning_max_tokens} if rsn and reasoning_max_tokens is not None else {})}
    if norm == "ollama":
        inf_cfg.update({"think": ollama_think, "num_ctx": ollama_num_ctx or 8192, "temperature": temperature})
    elif temperature is not None:
        inf_cfg["temperature"] = temperature
    for k, v in (("seed", seed), ("run_tag", run_tag)):
        if v is not None:
            inf_cfg[k] = v
    tasks_sha = sha256_file(ds_path / "tasks.jsonl")
    manifest = {"dataset_dir": str(ds_path), "tasks_jsonl_sha256": tasks_sha, "manifest_json_sha256": sha256_file(ds_path / "manifest.json"), "provider": norm, "condition": condition, "model": res_model, "inference_settings": inf_cfg, "system_instruction": SYSTEM_INSTRUCTION, "system_instruction_sha256": hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest(), "task_ids": [t.id for t in tasks], "task_count": len(tasks), "one_per_type": one_per_type, "stratified_18": stratified_18, "selection_meta": selection_meta, "dry_run": dry_run, "score_only": score_only, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    (out_path / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    keys = [make_cache_key(task_id=t.id, image_sha256=t.image_sha256, prompt_hash=prompt_sha256(t.question), model=res_model, provider=norm, condition=condition, thinking_level=lvl, reasoning_enabled=rsn, reasoning_max_tokens=reasoning_max_tokens if rsn else None, max_output_tokens=res_max, extra_config=extra_cfg) for t in tasks]
    if dry_run:
        return {"status": "dry_run_ok", "provider": norm, "condition": condition, "model": res_model, "dataset_verified": True, "tasks_jsonl_sha256": tasks_sha, "tasks_loaded": len(tasks), "cached_hits": sum(1 for k in keys if cache.get(k) is not None), "output_dir": str(out_path)}
    if not score_only:
        client = evaluator or _build_client(norm, res_model, res_max, lvl, rsn, reasoning_max_tokens, provider_allow_fallbacks, ollama_think, ollama_num_ctx, ollama_base_url, temperature, seed, timeout_seconds, max_retries)
        for idx, (task, key) in enumerate(zip(tasks, keys)):
            if cache.get(key) is not None:
                continue
            if delay_seconds > 0 and idx > 0:
                time.sleep(delay_seconds)
            inf = client.infer(task) if condition == "image_question" else client.infer(task, condition=condition)
            parsed = parse_answer(inf.raw_text, task.answer_type, task.task_type) if inf.error is None else None
            cache.put({"cache_key": key, "task_id": task.id, "task_type": task.task_type, "difficulty": task.difficulty, "provider": norm, "condition": condition, "actual_provider": inf.provider, "model": res_model, "model_version": inf.model_version, "thinking_level": lvl, "reasoning_enabled": rsn, "max_output_tokens": res_max, "prompt_hash": prompt_sha256(task.question), "raw_response": inf.raw_text, "parsed_answer": parsed.parsed if parsed else None, "parse_ok": parsed.parse_ok if parsed else False, "parse_error": parsed.error if parsed else None, "inference_error": inf.error, "http_status": inf.http_status, "error_body": inf.error_body, "request_id": inf.request_id, "finish_reason": inf.finish_reason, "attempts": inf.attempts, "attempt_latencies_ms": list(inf.attempt_latencies_ms), "latency_ms": inf.latency_ms, "usage": {"prompt_tokens": inf.prompt_tokens, "candidates_tokens": inf.candidates_tokens, "thoughts_tokens": inf.thoughts_tokens, "total_tokens": inf.total_tokens}, "has_reasoning": inf.has_reasoning, "response_structure": inf.response_structure, "timestamp_utc": datetime.now(timezone.utc).isoformat()})
            if stop_on_rate_limit and inf.http_status in stop_on_http_statuses:
                break
    gt_ids = {t.id for t in tasks}
    gt_records = [r for r in load_tasks(ds_path / "tasks.jsonl") if r["id"] in gt_ids] if (task_ids or stratified_18 or one_per_type or limit is not None) else load_tasks(ds_path / "tasks.jsonl")
    preds = _load_latest_predictions(cache_path)
    summary = score_predictions(gt_records, preds)
    summary["usage"] = _aggregate_usage([p for p in preds if p.get("task_id") in gt_ids])
    summary["run_manifest"] = manifest
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run blinded multimodal evaluation.")
    p.add_argument("--dataset", default="tasks/confirm_v1")
    p.add_argument("--out", default="results/gemini_pilot")
    p.add_argument("--provider", default="gemini", choices=list(VALID_PROVIDERS))
    p.add_argument("--condition", default="image_question", choices=list(VALID_CONDITIONS))
    p.add_argument("--model", default=None)
    p.add_argument("--thinking-level", default="MEDIUM", choices=list(VALID_THINKING_LEVELS) + ["NONE"])
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run-tag", default=None)
    p.add_argument("--max-output-tokens", type=int, default=None)
    p.add_argument("--reasoning-enabled", action="store_true")
    p.add_argument("--reasoning-max-tokens", type=int, default=None)
    p.add_argument("--provider-no-fallbacks", action="store_true")
    p.add_argument("--ollama-think", choices=("true", "false"), default=None)
    p.add_argument("--ollama-num-ctx", type=int, default=None)
    p.add_argument("--ollama-base-url", default=DEFAULT_OLLAMA_BASE_URL)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--delay-seconds", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--one-per-type", action="store_true")
    p.add_argument("--stratified-18", action="store_true")
    p.add_argument("--selection-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args(argv)
    sel_ids, sel_meta = None, None
    if args.selection_file:
        sp = Path(args.selection_file)
        sd = json.loads(sp.read_text(encoding="utf-8"))
        sel_ids = [str(tid) for tid in sd["task_ids"]]
        sel_meta = {"selection_file": str(sp), "selection_file_sha256": sha256_file(sp), "selection_version": sd.get("selection_version"), "seed": sd.get("seed")}
    res = run_evaluation(dataset_dir=args.dataset, output_dir=args.out, provider=args.provider, condition=args.condition, model=args.model, thinking_level=args.thinking_level, temperature=args.temperature, seed=args.seed, run_tag=args.run_tag, reasoning_enabled=True if args.reasoning_enabled else None, reasoning_max_tokens=args.reasoning_max_tokens, provider_allow_fallbacks=False if args.provider_no_fallbacks else None, ollama_think=None if args.ollama_think is None else args.ollama_think == "true", ollama_num_ctx=args.ollama_num_ctx, ollama_base_url=args.ollama_base_url, max_output_tokens=args.max_output_tokens, timeout_seconds=args.timeout, max_retries=args.max_retries, delay_seconds=args.delay_seconds, limit=args.limit, one_per_type=args.one_per_type, stratified_18=args.stratified_18, task_ids=sel_ids, selection_meta=sel_meta, dry_run=args.dry_run, score_only=args.score_only)
    print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
