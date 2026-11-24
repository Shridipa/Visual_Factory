"""Dataset serialisation, hashing and verification."""

from __future__ import annotations

import json
from pathlib import Path

from factory.dataset import generate_dataset, load_tasks, verify_dataset


def _write_config(tmp_path: Path) -> Path:
    config = {
        "dataset": "test",
        "version": "1.0.0",
        "base_seed": 20261124,
        "per_cell": 1,
        "max_attempts_per_task": 80,
        "task_types": [
            "shortest_route",
            "blocked_door",
            "critical_door",
            "reachable_rooms",
            "one_way_doors",
            "multi_floor",
        ],
        "difficulties": [1, 2, 3],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_small_dataset_is_complete_and_verifiable(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    out = tmp_path / "dataset"
    report = generate_dataset(config_path, out, quiet=True)

    assert report["counts"]["valid"] == 18
    assert report["counts"]["complete_cells"] == 18
    assert report["determinism"]["checked"] == 6
    assert report["determinism"]["passed"] == 6

    for name in (
        "tasks.jsonl",
        "rejections.jsonl",
        "candidate_rejections.jsonl",
        "review_queue.jsonl",
        "validation_report.json",
        "manifest.json",
    ):
        assert (out / name).exists(), name

    records = load_tasks(out / "tasks.jsonl")
    assert len(records) == 18
    for record in records:
        assert (out / record["image"]).exists()
        assert (out / "scenes" / f"{record['id']}.json").exists()
        spec_file = json.loads((out / "scenes" / f"{record['id']}.json").read_text("utf-8"))
        assert spec_file == record["spec"]
        assert record["validation"]["passed"] is True

    summary = verify_dataset(out)
    assert summary["ok"], summary["problems"]
    assert summary["verified"] == 18


def test_image_tampering_is_detected(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    out = tmp_path / "dataset"
    generate_dataset(config_path, out, quiet=True)
    record = load_tasks(out / "tasks.jsonl")[0]
    image_path = out / record["image"]
    image_path.write_bytes(image_path.read_bytes() + b"\x00")

    summary = verify_dataset(out)
    assert not summary["ok"]
    assert any("image hash mismatch" in problem for problem in summary["problems"])


def test_answer_tampering_is_detected(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    out = tmp_path / "dataset"
    generate_dataset(config_path, out, quiet=True)
    records = load_tasks(out / "tasks.jsonl")
    records[0]["answer"] = "-999"
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    summary = verify_dataset(out)
    assert not summary["ok"]
    assert any("answer mismatch" in problem for problem in summary["problems"])


def test_rejections_are_logged_separately(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    out = tmp_path / "dataset"
    report = generate_dataset(config_path, out, quiet=True)
    rejections = [
        json.loads(line)
        for line in (out / "rejections.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert len(rejections) == report["counts"]["rejected"]
    for rejection in rejections:
        assert rejection["stage"] in {"generation", "validation"}
        assert rejection["reason"]
