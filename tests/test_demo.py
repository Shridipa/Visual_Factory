"""Offline tests for the Track-02 interactive demo and case-study figure."""

from __future__ import annotations

from pathlib import Path

from eval.benchmark import run_demo


def test_run_demo_verifies_hashes_networkx_and_renders_figure(tmp_path: Path) -> None:
    fig_out = tmp_path / "fig5_case_studies.png"
    res = run_demo(
        dataset_dir="tasks/confirm_v1",
        m4_root="results/m4_multi_model",
        m311_csv="results/m3_11/confirm_per_task_breakdown.csv",
        render_figure=True,
        figure_out=fig_out,
    )
    assert len(res["cases"]) == 3
    for case in res["cases"]:
        assert case["image_sha256_verified"] is True
        assert case["solver_verified"] is True
        assert case["networkx_live_answer"] == case["ground_truth"]
        assert str(case["predictions"]["m311_decomposed"]) == str(case["ground_truth"])
    assert fig_out.exists()
