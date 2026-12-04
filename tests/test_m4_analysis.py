"""Offline tests for M4 stratified selection and knob/failure analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from eval.benchmark import generate_m4_analysis
from eval.benchmark import build_stratified_selections
from eval.core import load_blinded_tasks
from eval.run_eval import _select_stratified_18
from factory.dataset import load_tasks
from factory.spec import TASK_TYPES


def test_build_stratified_selections_balanced_and_deterministic(tmp_path: Path) -> None:
    p54_a, p18_a = build_stratified_selections("tasks/confirm_v1", tmp_path / "a", per_cell=3, seed=20261128)
    p54_b, p18_b = build_stratified_selections("tasks/confirm_v1", tmp_path / "b", per_cell=3, seed=20261128)
    assert p54_a.read_text(encoding="utf-8") == p54_b.read_text(encoding="utf-8")
    assert p18_a.read_text(encoding="utf-8") == p18_b.read_text(encoding="utf-8")

    sel54 = json.loads(p54_a.read_text(encoding="utf-8"))
    assert sel54["task_count"] == 54
    assert len(set(sel54["task_ids"])) == 54
    cell_counts = {}
    for item in sel54["selections"]:
        key = (item["task_type"], item["difficulty"])
        cell_counts[key] = cell_counts.get(key, 0) + 1
    assert len(cell_counts) == len(TASK_TYPES) * 3
    assert all(v == 3 for v in cell_counts.values())


def test_generate_m4_analysis_synthetic_end_to_end(tmp_path: Path) -> None:
    p54, _ = build_stratified_selections("tasks/confirm_v1", tmp_path, per_cell=3, seed=20261128)
    sel54 = json.loads(p54.read_text(encoding="utf-8"))
    gt_records = load_tasks("tasks/confirm_v1/tasks.jsonl")
    s18_ids = {t.id for t in _select_stratified_18(load_blinded_tasks("tasks/confirm_v1"))}
    gt18 = [r for r in gt_records if r["id"] in s18_ids]
    ids54 = set(sel54["task_ids"])
    gt54 = [r for r in gt_records if r["id"] in ids54]

    def _write_preds(arm: str, tasks: list[dict], correct_every: int, latency: float) -> None:
        d = tmp_path / arm
        d.mkdir(parents=True, exist_ok=True)
        with (d / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for r in tasks:
                num = int(str(r["id"]).rsplit("-", 1)[-1])
                ans = r["answer"] if num % correct_every == 0 else (-1 if r["answer_type"] == "int" else "Z9")
                rec = {
                    "cache_key": f"{arm}-{num}",
                    "task_id": r["id"],
                    "parsed_answer": ans,
                    "parse_ok": True,
                    "inference_error": None,
                    "latency_ms": latency,
                    "raw_response": str(ans),
                    "usage": {"prompt_tokens": 100, "candidates_tokens": 2, "thoughts_tokens": 0, "total_tokens": 102},
                }
                handle.write(json.dumps(rec) + "\n")

    _write_preds("qwen3_vl_4b_instruct_180_iq", gt_records, 4, 2000.0)
    _write_preds("qwen3_vl_4b_instruct_180_qo", gt_records, 6, 1500.0)
    _write_preds("qwen3_vl_4b_instruct_54_repeat", gt54, 4, 2000.0)
    _write_preds("gemini_2_5_flash_strat18", gt18, 3, 9000.0)
    _write_preds("gemini_3_5_flash_lite_strat18", gt18, 2, 5000.0)

    summary = generate_m4_analysis(
        dataset_dir="tasks/confirm_v1",
        m4_root=tmp_path,
        m311_breakdown="results/m3_11/confirm_per_task_breakdown.csv",
    )
    assert (tmp_path / "analysis" / "m4_summary.json").exists()
    assert (tmp_path / "analysis" / "knob_sensitivity.csv").exists()
    assert (tmp_path / "analysis" / "failure_diagnosis_cases.csv").exists()
    assert (tmp_path / "analysis" / "failure_sample_60.csv").exists()
    assert (tmp_path / "M4_REPORT.md").exists()
    assert len(summary["figures"]) == 4
    for fig in summary["figures"]:
        assert Path(fig).exists()

    assert summary["repeatability"]["qwen3-vl:4b-instruct"]["paired_tasks"] == 54
    assert summary["repeatability"]["qwen3-vl:4b-instruct"]["parsed_agreement"] == 1.0
    assert summary["total_diagnosed_failure_cases"] >= 50
    assert summary["failure_sample_60_count"] >= 50
    with (tmp_path / "analysis" / "failure_diagnosis_cases.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == summary["total_diagnosed_failure_cases"]
