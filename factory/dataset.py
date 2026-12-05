from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from .difficulty import difficulty_profiles, load_difficulty_config
from .generators import GENERATORS, RejectTask
from .render import check_label_fit, render_png_bytes, verify_rendered_evidence
from .solvers import solve as solve_primary
from .solvers_alt import solve as solve_alternative
from .spec import (
    GENERATOR_VERSION,
    SPEC_VERSION,
    TASK_PREFIX,
    TASK_TYPES,
    SceneSpec,
    distractor_namespace_problems,
)
from .templates import (
    AnswerFormatError,
    answer_type_for,
    expected_semantics,
    format_answer,
)
from .validate_ml import validate_task

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pilot_v2.json"


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def task_seed(base_seed: int, task_type: str, difficulty: int, index: int) -> int:
    digest = hashlib.sha256(f"{task_type}|{difficulty}|{index}".encode()).digest()
    return base_seed + int.from_bytes(digest[:4], "big") % 1_000_000


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for raw in handle if (line := raw.strip())]


def _write_jsonl(path: Path, items: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")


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
        image_bytes=payload,
        force_review=force_review,
    )
    spec_dict = spec.model_dump(mode="json")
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
        "spec": spec_dict,
        "query": built.query,
        "knobs": dict(spec.knobs),
        "spec_sha256": sha256_hex(canonical_json(spec_dict).encode()),
        "spec_version": SPEC_VERSION,
        "generator_version": GENERATOR_VERSION,
        "validation": validation,
    }
    return record, spec, payload


def check_determinism(record: dict[str, Any], difficulty_config: dict[str, Any]) -> tuple[bool, str]:
    try:
        built = GENERATORS[record["task_type"]](record["difficulty"], record["seed"], difficulty_config).generate(record["id"])
    except RejectTask as exc:
        return False, f"regeneration failed: {exc.reason}"
    if built.spec.model_dump(mode="json") != record["spec"]:
        return False, "scene specification differs"
    if built.question != record["question"]:
        return False, "question differs"
    if sha256_hex(render_png_bytes(built.spec)) != record["image_sha256"]:
        return False, "image hash differs"
    primary = solve_primary(built.spec, record["task_type"], built.query)
    _alt = solve_alternative(built.spec, record["task_type"], built.query)
    if format_answer(record["task_type"], primary, built.query) != record["answer"]:
        return False, "answer differs"
    return True, ""


def generate_dataset(config_path: str | Path = DEFAULT_CONFIG, output_dir: str | Path = "tasks/pilot_v2", *, quiet: bool = False) -> dict[str, Any]:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    images_dir, scenes_dir = out / "images", out / "scenes"
    for d in (out, images_dir, scenes_dir):
        d.mkdir(parents=True, exist_ok=True)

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
            collected = attempts = 0
            while collected < per_cell and attempts < max_slot_attempts:
                sequence += 1
                attempts += 1
                scene_id = f"fp-{prefix}-{sequence:04d}"
                seed = task_seed(base_seed, task_type, difficulty, collected * 1000 + attempts)
                attempt_failures: list[str] = []
                try:
                    record, _spec, payload = build_task(
                        task_type=task_type,
                        difficulty=difficulty,
                        seed=seed,
                        scene_id=scene_id,
                        difficulty_config=difficulty_config,
                        force_review=collected == 0,
                        attempt_log=attempt_failures,
                    )
                except (RejectTask, AnswerFormatError, ValidationError, KeyError) as exc:
                    rejections.append({"id": scene_id, "task_type": task_type, "difficulty": difficulty, "seed": seed, "stage": "generation", "reason": f"{type(exc).__name__}: {exc}"})
                    continue
                finally:
                    if attempt_failures:
                        candidate_entries.append({"id": scene_id, "task_type": task_type, "difficulty": difficulty, "seed": seed, "discarded_candidates": len(attempt_failures), "reasons": attempt_failures[-3:]})
                        candidate_reasons.update(r.split(": ", 1)[-1] for r in attempt_failures)

                if not record["validation"]["passed"]:
                    failures = [f"gate{c['gate']}:{c['name']}" for c in record["validation"]["checks"] if not c["passed"]]
                    rejections.append({"id": scene_id, "task_type": task_type, "difficulty": difficulty, "seed": seed, "stage": "validation", "reason": "; ".join(failures), "primary_answer": record["validation"]["primary_answer"], "alternative_answer": record["validation"]["alternative_answer"], "spec": record["spec"]})
                    continue

                (images_dir / f"{scene_id}.png").write_bytes(payload)
                (scenes_dir / f"{scene_id}.json").write_text(json.dumps(record["spec"], indent=2, sort_keys=True), encoding="utf-8")
                records.append(record)
                collected += 1

            cell_counts[f"{task_type}/d{difficulty}"] = collected
            if not quiet:
                print(f"  {task_type:16s} d{difficulty}  {collected}/{per_cell} ({attempts} attempts)", file=sys.stderr)

    tasks_path, rejections_path, candidates_path, review_path = out / "tasks.jsonl", out / "rejections.jsonl", out / "candidate_rejections.jsonl", out / "review_queue.jsonl"
    _write_jsonl(tasks_path, records)
    _write_jsonl(rejections_path, rejections)
    _write_jsonl(candidates_path, candidate_entries)

    sample: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for record in records:
        if record["task_type"] not in seen_types:
            seen_types.add(record["task_type"])
            sample.append(record)
    determinism_results = [{"id": r["id"], "passed": ok, "detail": detail} for r in sample for ok, detail in (check_determinism(r, difficulty_config),)]

    review_entries = [
        {"id": r["id"], "task_type": r["task_type"], "difficulty": r["difficulty"], "image": r["image"], "question": r["question"], "answer": r["answer"], "reason": r["validation"]["reviewer_notes"] or "depth check"}
        for r in records
        if r["validation"]["review_required"]
    ]
    _write_jsonl(review_path, review_entries)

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
        paths=(tasks_path, rejections_path, candidates_path, review_path),
    )
    (out / "validation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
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
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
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
    paths: tuple[Path, Path, Path, Path],
) -> dict[str, Any]:
    gate_stats: dict[str, dict[str, Any]] = {str(g): {"tested": 0, "passed": 0, "failed": 0, "failure_reasons": Counter()} for g in (1, 2, 3, 4, 5)}
    rejection_reasons: Counter[str] = Counter()
    for rej in rejections:
        stage, reason = rej.get("stage", "generation"), rej.get("reason", "")
        key = f"{stage}:{reason.split(':')[1].strip() if reason.startswith(('RejectTask', 'AnswerFormatError')) else reason}"
        rejection_reasons[key[:160]] += 1

    answer_values: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        for check in record["validation"]["checks"]:
            bucket = gate_stats[str(check["gate"])]
            bucket["tested"] += 1
            bucket["passed" if check["passed"] else "failed"] += 1
            if not check["passed"]:
                bucket["failure_reasons"][check["name"]] += 1
        answer_values[record["task_type"]][str(record["answer"])] += 1

    gates = {
        gate: {"tested": st["tested"], "passed": st["passed"], "failed": st["failed"], "failure_reasons": dict(st["failure_reasons"].most_common(10))}
        for gate, st in gate_stats.items()
    }
    observed: dict[str, dict[str, float]] = {}
    for level in (1, 2, 3):
        lvl_recs = [r for r in records if r["difficulty"] == level]
        if lvl_recs:
            observed[f"d{level}"] = {
                "mean_rooms": round(sum(len(r["spec"]["rooms"]) for r in lvl_recs) / len(lvl_recs), 2),
                "mean_doors": round(sum(len(r["spec"]["doors"]) for r in lvl_recs) / len(lvl_recs), 2),
                "mean_floors": round(sum(len(r["spec"]["floors"]) for r in lvl_recs) / len(lvl_recs), 2),
                "mean_blocked": round(sum(1 for r in lvl_recs for d in r["spec"]["doors"] if d["state"] == "blocked") / len(lvl_recs), 2),
            }

    artifacts = [{"path": p.name, "sha256": sha256_hex(b), "bytes": len(b)} for p in paths for b in (p.read_bytes(),)]
    per_cell = int(config.get("per_cell", 10))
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
            "target": per_cell * len(config.get("task_types", TASK_TYPES)) * len(config.get("difficulties", [1, 2, 3])),
            "by_task_type": dict(Counter(r["task_type"] for r in records)),
            "by_difficulty": dict(Counter(f"d{r['difficulty']}" for r in records)),
            "by_cell": cell_counts,
            "complete_cells": sum(1 for c in cell_counts.values() if c >= per_cell),
        },
        "gates": gates,
        "rejections": {
            "total": len(rejections),
            "by_reason": dict(rejection_reasons.most_common(20)),
            "candidates": {
                "log": paths[2].name,
                "slots_with_discards": len(candidate_entries),
                "discarded": sum(int(e["discarded_candidates"]) for e in candidate_entries),
                "by_reason": dict(candidate_reasons.most_common(20)),
            },
        },
        "answer_distributions": {tt: dict(c.most_common()) for tt, c in answer_values.items()},
        "difficulty": {"configured": difficulty_profiles(), "observed": observed},
        "determinism": {"checked": len(determinism), "passed": sum(1 for item in determinism if item["passed"]), "details": determinism},
        "review_queue": {"path": paths[3].name, "count": review_count},
        "artifacts": artifacts,
        "output_dir": str(out),
    }


def verify_dataset(directory: str | Path = "tasks/pilot_v2") -> dict[str, Any]:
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
        if spec.generator_version != "1.0.0":
            ns = distractor_namespace_problems(spec)
            if ns:
                problems.append(f"{identifier}: distractor namespace error ({ns[0]})")
            fit = check_label_fit(spec)
            if fit:
                problems.append(f"{identifier}: label fit error ({fit[0]})")
            with Image.open(image_path) as raw_img:
                ev = verify_rendered_evidence(spec, raw_img.convert("RGB"), task_type=record["task_type"], query=record["query"])
            if not ev["passed"]:
                problems.append(f"{identifier}: rendered evidence failed ({ev['issues'][0]})")
        verified += 1

    return {"directory": str(out), "tasks": len(records), "verified": verified, "problems": problems, "ok": not problems}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visual Task Factory dataset tooling")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="dataset config JSON")
    parser.add_argument("--out", default="tasks/pilot_v2", help="output directory")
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


if __name__ == "__main__":
    raise SystemExit(main())
