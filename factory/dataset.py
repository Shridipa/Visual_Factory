"""Dataset orchestration: generate, validate, hash and serialise tasks.

The pilot dataset is produced entirely from seeds: for a fixed
``(task_type, difficulty, seed, generator version)`` the scene, image, question
and answer are reproducible byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from .difficulty import difficulty_profiles, load_difficulty_config
from .generators import GENERATORS, RejectTask
from .render import render_png_bytes
from .solvers import solve as solve_primary
from .solvers_alt import solve as solve_alternative
from .spec import (
    GENERATOR_VERSION,
    SPEC_VERSION,
    TASK_PREFIX,
    TASK_TYPES,
    SceneSpec,
)
from .templates import AnswerFormatError, answer_type_for, expected_semantics, format_answer
from .validate_ml import validate_task

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pilot.json"


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def task_seed(base_seed: int, task_type: str, difficulty: int, index: int) -> int:
    """Deterministic seed for one slot, independent of iteration order."""

    digest = hashlib.sha256(f"{task_type}|{difficulty}|{index}".encode()).digest()
    return base_seed + int.from_bytes(digest[:4], "big") % 1_000_000


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Read ``tasks.jsonl`` into memory (helper for the evaluation owner)."""

    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# --------------------------------------------------------------------------
# One task
# --------------------------------------------------------------------------
def build_task(
    *,
    task_type: str,
    difficulty: int,
    seed: int,
    scene_id: str,
    difficulty_config: dict[str, Any] | None = None,
    force_review: bool = False,
    attempt_log: list[str] | None = None,
) -> tuple[dict[str, Any], SceneSpec, bytes]:
    """Generate one task and compute its ground truth from both solvers.

    ``attempt_log``, when given, receives one entry per candidate scene the
    generator discarded before settling on the returned one, so callers can
    publish that evidence instead of hiding it.
    """

    generator = GENERATORS[task_type](difficulty, seed, difficulty_config)
    built = generator.generate(scene_id)
    if attempt_log is not None:
        attempt_log.extend(generator.attempt_failures)
    spec = built.spec

    primary = solve_primary(spec, task_type, built.query)
    alternative = solve_alternative(spec, task_type, built.query)
    answer = format_answer(task_type, primary, built.query)

    payload = render_png_bytes(spec)
    image_sha = sha256_hex(payload)
    answer_type = answer_type_for(task_type, built.query)

    validation = validate_task(
        spec=spec,
        task_type=task_type,
        query=built.query,
        question=built.question,
        primary=primary,
        alternative=alternative,
        answer=answer,
        answer_type=answer_type,
        image_sha256=image_sha,
        force_review=force_review,
    )

    record: dict[str, Any] = {
        "id": scene_id,
        "task_type": task_type,
        "difficulty": difficulty,
        "seed": seed,
        "image": f"images/{scene_id}.png",
        "image_sha256": image_sha,
        "question": built.question,
        "answer": answer,
        "answer_type": answer_type,
        "answer_semantics": expected_semantics(task_type, built.query),
        "spec": spec.model_dump(mode="json"),
        "query": built.query,
        "knobs": dict(spec.knobs),
        "spec_sha256": sha256_hex(canonical_json(spec.model_dump(mode="json")).encode()),
        "spec_version": SPEC_VERSION,
        "generator_version": GENERATOR_VERSION,
        "validation": validation,
    }
    return record, spec, payload


def check_determinism(record: dict[str, Any], difficulty_config: dict[str, Any]) -> tuple[bool, str]:
    """Regenerate a task from its recorded seed and compare every artefact."""

    try:
        built = GENERATORS[record["task_type"]](
            record["difficulty"], record["seed"], difficulty_config
        ).generate(record["id"])
    except RejectTask as exc:
        return False, f"regeneration failed: {exc.reason}"

    if built.spec.model_dump(mode="json") != record["spec"]:
        return False, "scene specification differs"
    if built.question != record["question"]:
        return False, "question differs"
    if sha256_hex(render_png_bytes(built.spec)) != record["image_sha256"]:
        return False, "image hash differs"

    primary = solve_primary(built.spec, record["task_type"], built.query)
    alternative = solve_alternative(built.spec, record["task_type"], built.query)
    answer = format_answer(record["task_type"], primary, built.query)
    if answer != record["answer"]:
        return False, "answer differs"
    return True, ""


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def generate_dataset(
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = "tasks/pilot",
    *,
    quiet: bool = False,
) -> dict[str, Any]:
    """Generate a dataset described by ``config_path`` into ``output_dir``."""

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    images_dir = out / "images"
    scenes_dir = out / "scenes"
    for directory in (out, images_dir, scenes_dir):
        directory.mkdir(parents=True, exist_ok=True)

    difficulty_config = load_difficulty_config()
    per_cell = int(config.get("per_cell", 10))
    max_slot_attempts = int(config.get("max_attempts_per_task", 60))
    base_seed = int(config.get("base_seed", 0))
    task_types = list(config.get("task_types", TASK_TYPES))
    difficulties = [int(level) for level in config.get("difficulties", [1, 2, 3])]

    records: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    candidate_entries: list[dict[str, Any]] = []
    candidate_reasons: Counter[str] = Counter()
    cell_counts: dict[str, int] = {}
    sequence = 0

    for task_type in task_types:
        prefix = TASK_PREFIX[task_type]
        for difficulty in difficulties:
            collected = 0
            attempts = 0
            while collected < per_cell and attempts < max_slot_attempts:
                sequence += 1
                attempts += 1
                scene_id = f"fp-{prefix}-{sequence:04d}"
                seed = task_seed(base_seed, task_type, difficulty, collected * 1000 + attempts)
                force_review = collected == 0  # one review sample per cell
                attempt_failures: list[str] = []
                try:
                    record, _spec, payload = build_task(
                        task_type=task_type,
                        difficulty=difficulty,
                        seed=seed,
                        scene_id=scene_id,
                        difficulty_config=difficulty_config,
                        force_review=force_review,
                        attempt_log=attempt_failures,
                    )
                except (RejectTask, AnswerFormatError, ValidationError, KeyError) as exc:
                    rejections.append(
                        {
                            "id": scene_id,
                            "task_type": task_type,
                            "difficulty": difficulty,
                            "seed": seed,
                            "stage": "generation",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                finally:
                    if attempt_failures:
                        candidate_entries.append(
                            {
                                "id": scene_id,
                                "task_type": task_type,
                                "difficulty": difficulty,
                                "seed": seed,
                                "discarded_candidates": len(attempt_failures),
                                "reasons": attempt_failures[-3:],
                            }
                        )
                        candidate_reasons.update(
                            reason.split(": ", 1)[-1] for reason in attempt_failures
                        )

                if not record["validation"]["passed"]:
                    failures = [
                        f"gate{check['gate']}:{check['name']}"
                        for check in record["validation"]["checks"]
                        if not check["passed"]
                    ]
                    rejections.append(
                        {
                            "id": scene_id,
                            "task_type": task_type,
                            "difficulty": difficulty,
                            "seed": seed,
                            "stage": "validation",
                            "reason": "; ".join(failures),
                            "primary_answer": record["validation"]["primary_answer"],
                            "alternative_answer": record["validation"]["alternative_answer"],
                            "spec": record["spec"],
                        }
                    )
                    continue

                (images_dir / f"{scene_id}.png").write_bytes(payload)
                (scenes_dir / f"{scene_id}.json").write_text(
                    json.dumps(record["spec"], indent=2, sort_keys=True), encoding="utf-8"
                )
                records.append(record)
                collected += 1

            cell_counts[f"{task_type}/d{difficulty}"] = collected
            if not quiet:
                print(
                    f"  {task_type:16s} d{difficulty}  {collected}/{per_cell} "
                    f"({attempts} attempts)",
                    file=sys.stderr,
                )

    tasks_path = out / "tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    rejections_path = out / "rejections.jsonl"
    with rejections_path.open("w", encoding="utf-8") as handle:
        for rejection in rejections:
            handle.write(json.dumps(rejection, sort_keys=True, ensure_ascii=False) + "\n")

    candidates_path = out / "candidate_rejections.jsonl"
    with candidates_path.open("w", encoding="utf-8") as handle:
        for entry in candidate_entries:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")

    # -- determinism evidence ---------------------------------------------
    sample: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for record in records:
        if record["task_type"] not in seen_types:
            seen_types.add(record["task_type"])
            sample.append(record)
    determinism_results = []
    for record in sample:
        ok, detail = check_determinism(record, difficulty_config)
        determinism_results.append({"id": record["id"], "passed": ok, "detail": detail})
    determinism_passed = sum(1 for item in determinism_results if item["passed"])

    # -- review queue ------------------------------------------------------
    review_entries = [
        {
            "id": record["id"],
            "task_type": record["task_type"],
            "difficulty": record["difficulty"],
            "image": record["image"],
            "question": record["question"],
            "answer": record["answer"],
            "reason": record["validation"]["reviewer_notes"] or "depth check",
        }
        for record in records
        if record["validation"]["review_required"]
    ]
    review_path = out / "review_queue.jsonl"
    with review_path.open("w", encoding="utf-8") as handle:
        for entry in review_entries:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")

    report = _build_report(
        config=config,
        records=records,
        rejections=rejections,
        candidate_entries=candidate_entries,
        candidate_reasons=candidate_reasons,
        cell_counts=cell_counts,
        determinism=determinism_results,
        review_count=len(review_entries),
        out=out,
        tasks_path=tasks_path,
        rejections_path=rejections_path,
        candidates_path=candidates_path,
        review_path=review_path,
    )
    report_path = out / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    manifest = {
        "dataset": config.get("dataset", "pilot"),
        "version": config.get("version", "1.0.0"),
        "generated_at": report["generated_at"],
        "spec_version": SPEC_VERSION,
        "generator_version": GENERATOR_VERSION,
        "counts": report["counts"],
        "difficulty": report["difficulty"],
        "determinism": report["determinism"],
        "artifacts": report["artifacts"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def _build_report(
    *,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    rejections: list[dict[str, Any]],
    candidate_entries: list[dict[str, Any]],
    candidate_reasons: Counter[str],
    cell_counts: dict[str, int],
    determinism: list[dict[str, Any]],
    review_count: int,
    out: Path,
    tasks_path: Path,
    rejections_path: Path,
    candidates_path: Path,
    review_path: Path,
) -> dict[str, Any]:
    gate_stats: dict[str, dict[str, Any]] = {
        str(gate): {"tested": 0, "passed": 0, "failed": 0, "failure_reasons": Counter()}
        for gate in (1, 2, 3, 4, 5)
    }
    rejection_reasons: Counter[str] = Counter()
    for rejection in rejections:
        stage = rejection.get("stage", "generation")
        reason = rejection.get("reason", "")
        key = f"{stage}:{reason.split(':')[1].strip() if reason.startswith(('RejectTask', 'AnswerFormatError')) else reason}"
        rejection_reasons[key[:160]] += 1

    answer_values: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        validation = record["validation"]
        for check in validation["checks"]:
            bucket = gate_stats[str(check["gate"])]
            bucket["tested"] += 1
            bucket["passed" if check["passed"] else "failed"] += 1
            if not check["passed"]:
                bucket["failure_reasons"][check["name"]] += 1
        answer_values[record["task_type"]][str(record["answer"])] += 1

    gates = {}
    for gate, stats in gate_stats.items():
        gates[gate] = {
            "tested": stats["tested"],
            "passed": stats["passed"],
            "failed": stats["failed"],
            "failure_reasons": dict(stats["failure_reasons"].most_common(10)),
        }

    by_task_type: Counter[str] = Counter(record["task_type"] for record in records)
    by_difficulty: Counter[str] = Counter(f"d{record['difficulty']}" for record in records)
    observed: dict[str, dict[str, float]] = {}
    for level in (1, 2, 3):
        level_records = [record for record in records if record["difficulty"] == level]
        if not level_records:
            continue
        observed[f"d{level}"] = {
            "mean_rooms": round(sum(len(r["spec"]["rooms"]) for r in level_records) / len(level_records), 2),
            "mean_doors": round(sum(len(r["spec"]["doors"]) for r in level_records) / len(level_records), 2),
            "mean_floors": round(sum(len(r["spec"]["floors"]) for r in level_records) / len(level_records), 2),
            "mean_blocked": round(
                sum(
                    1
                    for r in level_records
                    for door in r["spec"]["doors"]
                    if door["state"] == "blocked"
                )
                / len(level_records),
                2,
            ),
        }

    artifacts = []
    for path in (tasks_path, rejections_path, candidates_path, review_path):
        payload = path.read_bytes()
        artifacts.append(
            {"path": path.name, "sha256": sha256_hex(payload), "bytes": len(payload)}
        )

    return {
        "dataset": config.get("dataset", "pilot"),
        "version": config.get("version", "1.0.0"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "spec_version": SPEC_VERSION,
        "generator_version": GENERATOR_VERSION,
        "counts": {
            "valid": len(records),
            "rejected": len(rejections),
            "attempted": len(records) + len(rejections),
            "target": int(config.get("per_cell", 10))
            * len(config.get("task_types", TASK_TYPES))
            * len(config.get("difficulties", [1, 2, 3])),
            "by_task_type": dict(by_task_type),
            "by_difficulty": dict(by_difficulty),
            "by_cell": cell_counts,
            "complete_cells": sum(
                1 for count in cell_counts.values() if count >= int(config.get("per_cell", 10))
            ),
        },
        "gates": gates,
        "rejections": {
            "total": len(rejections),
            "by_reason": dict(rejection_reasons.most_common(20)),
            "candidates": {
                "log": candidates_path.name,
                "slots_with_discards": len(candidate_entries),
                "discarded": sum(
                    int(entry["discarded_candidates"]) for entry in candidate_entries
                ),
                "by_reason": dict(candidate_reasons.most_common(20)),
            },
        },
        "answer_distributions": {
            task_type: dict(counter.most_common()) for task_type, counter in answer_values.items()
        },
        "difficulty": {
            "configured": difficulty_profiles(),
            "observed": observed,
        },
        "determinism": {
            "checked": len(determinism),
            "passed": sum(1 for item in determinism if item["passed"]),
            "details": determinism,
        },
        "review_queue": {"path": review_path.name, "count": review_count},
        "artifacts": artifacts,
        "output_dir": str(out),
    }


# --------------------------------------------------------------------------
# Verification (used by tests and by the evaluation owner)
# --------------------------------------------------------------------------
def verify_dataset(directory: str | Path = "tasks/pilot") -> dict[str, Any]:
    """Re-check a generated dataset: files, hashes, schema and answers."""

    out = Path(directory)
    records = load_tasks(out / "tasks.jsonl")
    problems: list[str] = []
    verified = 0

    for record in records:
        identifier = record.get("id", "<missing id>")
        image_path = out / record.get("image", "")
        if not image_path.exists():
            problems.append(f"{identifier}: image missing")
            continue
        if sha256_hex(image_path.read_bytes()) != record.get("image_sha256"):
            problems.append(f"{identifier}: image hash mismatch")
        try:
            spec = SceneSpec.model_validate(record["spec"])
        except (ValidationError, KeyError) as exc:
            problems.append(f"{identifier}: invalid spec ({exc})")
            continue
        if sha256_hex(canonical_json(spec.model_dump(mode="json")).encode()) != record.get("spec_sha256"):
            problems.append(f"{identifier}: spec hash mismatch")

        primary = solve_primary(spec, record["task_type"], record["query"])
        alternative = solve_alternative(spec, record["task_type"], record["query"])
        try:
            answer = format_answer(record["task_type"], primary, record["query"])
        except AnswerFormatError as exc:
            problems.append(f"{identifier}: {exc}")
            continue
        if primary != alternative:
            problems.append(f"{identifier}: solvers disagree")
        if answer != record.get("answer"):
            problems.append(f"{identifier}: answer mismatch ({answer!r} != {record.get('answer')!r})")
        if record["task_type"] not in TASK_TYPES:
            problems.append(f"{identifier}: unknown task type {record['task_type']}")
        verified += 1

    return {
        "directory": str(out),
        "tasks": len(records),
        "verified": verified,
        "problems": problems,
        "ok": not problems,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visual Task Factory dataset tooling")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="dataset config JSON")
    parser.add_argument("--out", default="tasks/pilot", help="output directory")
    parser.add_argument("--verify", action="store_true", help="verify an existing dataset instead")
    parser.add_argument("--quiet", action="store_true", help="suppress per-cell progress")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify:
        summary = verify_dataset(args.out)
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    report = generate_dataset(args.config, args.out, quiet=args.quiet)
    print(json.dumps({key: report[key] for key in ("counts", "gates", "determinism")}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
