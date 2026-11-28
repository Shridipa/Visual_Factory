from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from factory.dataset import load_tasks
from factory.solvers import reachable_within, shortest_transitions, solve
from factory.spec import TASK_TYPES, SceneSpec

from .clients import OllamaEvaluator
from .core import (
    _gt_class,
    exact_mcnemar_test,
    load_blinded_tasks,
    score_predictions,
    sha256_file,
    wilson_ci,
)
from .run_eval import (
    _aggregate_usage,
    _load_latest_predictions,
    _select_stratified_18,
    run_evaluation,
)

DEFAULT_DATASET_DIR = Path("tasks/confirm_v1")
DEFAULT_OUT_ROOT = Path("results/m4_multi_model")
DEFAULT_M311_BREAKDOWN = Path("results/m3_11/confirm_per_task_breakdown.csv")
DEFAULT_M4_SEED = 20261128
ACTIVE_KNOBS = ("difficulty", "floors", "rooms", "blocked_doors", "one_way", "distractors", "contrast", "label_noise", "extra_doors", "extra_stairs", "grid_width", "grid_height")
ORDINAL_KNOBS = frozenset(ACTIVE_KNOBS)
DEFAULT_CASE_IDS = ("fp-route-0001", "fp-oneway-0121", "fp-multi-0151")


def build_stratified_selections(dataset_dir: str | Path = DEFAULT_DATASET_DIR, out_root: str | Path = DEFAULT_OUT_ROOT, *, per_cell: int = 3, seed: int = DEFAULT_M4_SEED) -> tuple[Path, Path]:
    ds_path, root = Path(dataset_dir), Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    tasks_path = ds_path / "tasks.jsonl"
    tasks_sha = sha256_file(tasks_path)
    by_cell: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in load_tasks(tasks_path):
        by_cell[str(rec["task_type"]), int(rec["difficulty"])].append(rec)
    rng = random.Random(seed)
    s54, s18 = [], []
    for tt in TASK_TYPES:
        for diff in (1, 2, 3):
            cands = list(by_cell[tt, diff])
            rng.shuffle(cands)
            bkts: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in cands:
                bkts[_gt_class(tt, c["answer"])].append(c)
            keys = list(bkts)
            rng.shuffle(keys)
            chosen: list[dict[str, Any]] = []
            while len(chosen) < per_cell and any(bkts[k] for k in keys):
                for ck in keys:
                    if bkts[ck] and len(chosen) < per_cell:
                        chosen.append(bkts[ck].pop(0))
            for idx, item in enumerate(chosen):
                entry = {"task_id": item["id"], "task_type": tt, "difficulty": diff, "image": item["image"], "image_sha256": item["image_sha256"], "ground_truth_answer": item["answer"], "ground_truth_class": _gt_class(tt, item["answer"])}
                s54.append(entry)
                if idx == 0:
                    s18.append(entry)
    p54, p18 = root / "selection_54.json", root / "selection_18.json"
    for path, ver, pc, items in ((p54, "m4_stratified_54_v1", per_cell, s54), (p18, "m4_stratified_18_v1", 1, s18)):
        path.write_text(json.dumps({"selection_version": ver, "seed": seed, "per_cell": pc, "dataset_dir": str(ds_path), "tasks_jsonl_sha256": tasks_sha, "task_count": len(items), "task_ids": [x["task_id"] for x in items], "selections": items}, indent=2, sort_keys=True), encoding="utf-8")
    return (p54, p18)


def _sel_meta(path: Path) -> tuple[list[str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return ([str(t) for t in data["task_ids"]], {"selection_file": str(path), "selection_file_sha256": sha256_file(path), "selection_version": data.get("selection_version"), "seed": data.get("seed")})


def _run_suite(arms: list[dict[str, Any]], dataset_dir: str | Path, out_root: str | Path, provider: str) -> list[dict[str, Any]]:
    root = Path(out_root)
    results = []
    for arm in arms:
        summary = run_evaluation(dataset_dir=dataset_dir, output_dir=root / arm["name"], provider=provider, condition=arm["condition"], model=arm["model"], thinking_level=arm.get("thinking"), ollama_num_ctx=arm.get("num_ctx"), max_output_tokens=arm["max_tokens"], temperature=0.0, seed=42, run_tag=arm["run_tag"], timeout_seconds=arm["timeout"], max_retries=arm["retries"], delay_seconds=arm.get("delay", 0.0), stop_on_rate_limit=True, task_ids=arm.get("task_ids"), selection_meta=arm.get("selection_meta"))
        ov = summary["overall"]
        results.append({"arm": arm["name"], "status": ov.get("status"), "correct": ov.get("correct"), "total": ov.get("total"), "accuracy": ov.get("accuracy")})
    return results


def run_local_suite(dataset_dir: str | Path = DEFAULT_DATASET_DIR, out_root: str | Path = DEFAULT_OUT_ROOT) -> list[dict[str, Any]]:
    root = Path(out_root)
    p54 = root / "selection_54.json"
    if not p54.exists():
        p54, _ = build_stratified_selections(dataset_dir, root)
    ids54, m54 = _sel_meta(p54)
    common = {"model": "qwen3-vl:4b-instruct", "num_ctx": 8192, "max_tokens": 2048, "timeout": 120.0, "retries": 1}
    arms = [{"name": "qwen3_vl_4b_instruct_180_iq", "condition": "image_question", "run_tag": "run1", **common}, {"name": "qwen3_vl_4b_instruct_180_qo", "condition": "question_only", "run_tag": "run1", **common}, {"name": "qwen3_vl_4b_instruct_54_repeat", "condition": "image_question", "task_ids": ids54, "selection_meta": m54, "run_tag": "run2", **common}]
    return _run_suite(arms, dataset_dir, root, "ollama")


def run_cloud_suite(dataset_dir: str | Path = DEFAULT_DATASET_DIR, out_root: str | Path = DEFAULT_OUT_ROOT) -> list[dict[str, Any]]:
    root = Path(out_root)
    p54, p18 = root / "selection_54.json", root / "selection_18.json"
    if not p54.exists() or not p18.exists():
        p54, p18 = build_stratified_selections(dataset_dir, root)
    ids54, m54 = _sel_meta(p54)
    ids18, m18 = _sel_meta(p18)
    base = {"max_tokens": 4096, "timeout": 90.0, "retries": 2}
    arms = [{"name": "gemini_3_5_flash_54_iq", "model": "gemini-3.5-flash", "thinking": "LOW", "condition": "image_question", "delay": 2.0, "task_ids": ids54, "selection_meta": m54, "run_tag": "run1", **base}, {"name": "gemini_2_5_flash_54_iq", "model": "gemini-2.5-flash", "thinking": "NONE", "condition": "image_question", "delay": 2.5, "task_ids": ids54, "selection_meta": m54, "run_tag": "run1", **base}, {"name": "gemini_3_5_flash_54_qo", "model": "gemini-3.5-flash", "thinking": "LOW", "condition": "question_only", "delay": 1.5, "task_ids": ids54, "selection_meta": m54, "run_tag": "run1", **base}, {"name": "gemini_3_5_flash_18_repeat", "model": "gemini-3.5-flash", "thinking": "LOW", "condition": "image_question", "delay": 2.0, "task_ids": ids18, "selection_meta": m18, "run_tag": "run2", **base}]
    return _run_suite(arms, dataset_dir, root, "gemini")


def _relaxed_spec(spec: SceneSpec, *, open_blocked: bool = False, undirected: bool = False) -> SceneSpec:
    raw = spec.model_dump(mode="python")
    for d in raw["doors"]:
        if open_blocked and d["state"] == "blocked":
            d["state"] = "open"
        if undirected and d["direction"] != "both":
            d["direction"] = "both"
    return SceneSpec.model_validate(raw)


def _extract_facts(record: dict[str, Any]) -> dict[str, Any]:
    spec = SceneSpec.model_validate(record["spec"])
    tt, q = str(record["task_type"]), dict(record["query"])
    start_id, exit_lbl = str(q.get("start_room") or spec.rooms[0].id), str(q.get("exit_label") or "E1")
    rlbl = {r.id: r.label for r in spec.rooms}
    desks = [f"{d.label}@{rlbl[d.room_id]}" for d in spec.distractors if d.label.startswith("D") and d.label[1:].isdigit()]
    unb_spec = _relaxed_spec(spec, open_blocked=True)
    und_spec = _relaxed_spec(spec, undirected=True)
    rel_spec = _relaxed_spec(spec, open_blocked=True, undirected=True)
    return {
        "floor_count": len(spec.floors),
        "desk_d_distractors": desks,
        "true_exit_route_steps": shortest_transitions(spec, start_id, exit_lbl),
        "unblocked_exit_baseline": reachable_within(unb_spec, start_id, int(q["max_transitions"])) if tt == "reachable_rooms" else shortest_transitions(unb_spec, start_id, exit_lbl),
        "undirected_exit_baseline": None if tt == "reachable_rooms" else shortest_transitions(und_spec, start_id, exit_lbl),
        "all_relaxed_exit_baseline": None if tt == "reachable_rooms" else shortest_transitions(rel_spec, start_id, exit_lbl),
    }


def _score_m311(csv_path: Path, gt_records: list[dict[str, Any]]) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8") as handle:
        by_id = {str(r["task_id"]): r for r in csv.DictReader(handle)}
    preds = []
    for gt in gt_records:
        row = by_id.get(str(gt["id"]))
        if not row:
            continue
        ans_raw = row["pred"]
        try:
            parsed = int(ans_raw) if gt["answer_type"] == "int" else (ans_raw or None)
        except (TypeError, ValueError):
            parsed = None
        preds.append({"task_id": str(gt["id"]), "parsed_answer": parsed, "parse_ok": parsed is not None, "inference_error": None, "latency_ms": float(row["latency_ms"]) if row.get("latency_ms") else None})
    return score_predictions(gt_records, preds)


def _repeatability(r1_preds: list[dict[str, Any]], r2_preds: list[dict[str, Any]], gt_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    p1 = {str(r["task_id"]): r for r in r1_preds if r.get("inference_error") is None}
    p2 = {str(r["task_id"]): r for r in r2_preds if r.get("inference_error") is None}
    shared = sorted(set(p1) & set(p2) & set(gt_by_id))
    if not shared:
        return {"paired_tasks": 0, "status": "unavailable"}
    raw_m = parsed_m = agree = c2w = w2c = 0
    drift: list[dict[str, Any]] = []
    for tid in shared:
        a, b, g = p1[tid], p2[tid], gt_by_id[tid]
        raw_m += int((a.get("raw_response") or "").strip() == (b.get("raw_response") or "").strip())
        if a.get("parsed_answer") == b.get("parsed_answer"):
            parsed_m += 1
        else:
            drift.append({"task_id": tid, "task_type": g["task_type"], "ground_truth": g["answer"], "run1_pred": a.get("parsed_answer"), "run2_pred": b.get("parsed_answer")})
        ok1, ok2 = bool(a.get("parse_ok")) and a.get("parsed_answer") == g["answer"], bool(b.get("parse_ok")) and b.get("parsed_answer") == g["answer"]
        agree, c2w, w2c = agree + int(ok1 == ok2), c2w + int(ok1 and not ok2), w2c + int(not ok1 and ok2)
    n = len(shared)
    return {"status": "ok", "paired_tasks": n, "raw_exact_matches": raw_m, "raw_agreement": round(raw_m / n, 4), "parsed_exact_matches": parsed_m, "parsed_agreement": round(parsed_m / n, 4), "correctness_agreement": round(agree / n, 4), "flips_correct_to_wrong": c2w, "flips_wrong_to_correct": w2c, "drift_examples": drift[:20]}


def _paired_comparison(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    ma = {r["task_id"]: r for r in rows_a if r["state"] not in ("not_attempted", "inference_failure")}
    mb = {r["task_id"]: r for r in rows_b if r["state"] not in ("not_attempted", "inference_failure")}
    shared = sorted(set(ma) & set(mb))
    if not shared:
        return {"status": "unavailable", "n_shared": 0}
    bo = sum(1 for t in shared if ma[t]["is_correct"] and mb[t]["is_correct"])
    ao = sum(1 for t in shared if ma[t]["is_correct"] and not mb[t]["is_correct"])
    bo_only = sum(1 for t in shared if not ma[t]["is_correct"] and mb[t]["is_correct"])
    aa, ab = (bo + ao) / len(shared), (bo + bo_only) / len(shared)
    return {"status": "ok", "n_shared": len(shared), "acc_a": round(aa, 4), "acc_b": round(ab, 4), "delta_pp": round((aa - ab) * 100.0, 2), "both_correct": bo, "a_only_correct": ao, "b_only_correct": bo_only, "both_wrong": len(shared) - bo - ao - bo_only, "mcnemar": exact_mcnemar_test(ao, bo_only)}


def _diagnose_failure(gt: dict[str, Any], row: dict[str, Any], raw_pred: dict[str, Any], facts: dict[str, Any]) -> tuple[str, str]:
    if row["state"] == "inference_failure":
        return ("inference_error", str(raw_pred.get("inference_error") or "api_error")[:160])
    if row["state"] == "parse_failure":
        return ("output_format_error", str(raw_pred.get("parse_error") or "parse_failed"))
    pred, ga, tt = row["predicted"], gt["answer"], str(gt["task_type"])
    if isinstance(pred, int) and isinstance(ga, int):
        for key, cat, msg in (
            ("unblocked_exit_baseline", "blocked_door_trap", "Predicted {p} matches unblocked baseline ({b}), ignoring red-X blockage"),
            ("undirected_exit_baseline", "oneway_reversal_trap", "Predicted {p} matches undirected route ({b}), traversing one-way arrow backwards"),
            ("all_relaxed_exit_baseline", "combined_constraint_trap", "Predicted {p} ignores both blocked and one-way constraints ({b})"),
        ):
            base = facts.get(key)
            if base is not None and base != ga and pred == base:
                return (cat, msg.format(p=pred, b=base))
        if -1 not in (pred, ga) and abs(pred - ga) == 1:
            return ("off_by_one_counting", f"Numeric answer off by 1 ({pred} vs GT {ga})")
    desk_labels = {d.split("@")[0] for d in facts.get("desk_d_distractors", [])}
    if isinstance(pred, str) and pred in desk_labels:
        return ("desk_distractor_confusion", f"Predicted label {pred} matches room desk decoy {sorted(desk_labels)}")
    if tt == "multi_floor":
        return ("multi_floor_connectivity", f"Multi-floor error ({pred} vs GT {ga}) across {facts.get('floor_count')} floors")
    return ("other_spatial_reasoning", f"Mismatch on {tt} ({pred} vs GT {ga})")


def _route_bucket(steps: int) -> str:
    return "unreachable" if steps == -1 else ("1-3_doors" if steps <= 3 else ("4-5_doors" if steps <= 5 else "6+_doors"))


def _knob_slices(arm_rows: dict[str, list[dict[str, Any]]], gt_by_id: dict[str, dict[str, Any]], facts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    csv_rows, nested = [], {}
    factors = [(k, lambda g, k=k: gt_by_id[g]["knobs"][k], k in ORDINAL_KNOBS) for k in ACTIVE_KNOBS] + [
        ("task_type", lambda g: gt_by_id[g]["task_type"], False),
        ("true_route_bucket", lambda g: _route_bucket(int(facts[g]["true_exit_route_steps"])), False),
        ("blocked_shortcut_trap", lambda g: facts[g]["unblocked_exit_baseline"] is not None and facts[g]["unblocked_exit_baseline"] != gt_by_id[g]["answer"], False),
        ("oneway_shortcut_trap", lambda g: facts[g]["undirected_exit_baseline"] is not None and facts[g]["undirected_exit_baseline"] != gt_by_id[g]["answer"], False),
        ("has_desk_d_distractor", lambda g: bool(facts[g]["desk_d_distractors"]), False),
    ]
    for arm, rows in arm_rows.items():
        ev_rows = [r for r in rows if r["state"] not in ("not_attempted", "inference_failure")]
        nested[arm] = {}
        for fname, getter, is_ord in factors:
            grp, xs, ys = defaultdict(list), [], []
            for r in ev_rows:
                val, ok = getter(r["task_id"]), int(bool(r["is_correct"]))
                grp[val].append(ok)
                if is_ord and isinstance(val, (int, float)):
                    xs.append(float(val))
                    ys.append(ok)
            levels = {}
            for val in sorted(grp, key=lambda x: (str(type(x)), str(x))):
                oks = grp[val]
                n, k_ok = len(oks), sum(oks)
                acc = round(k_ok / n, 4) if n else None
                lo, hi = wilson_ci(k_ok, n) if n else (None, None)
                levels[str(val)] = {"n": n, "correct": k_ok, "accuracy": acc, "wilson_ci_95": [lo, hi]}
                csv_rows.append({"arm": arm, "factor": fname, "value": str(val), "n": n, "correct": k_ok, "accuracy": acc, "ci_low": lo, "ci_high": hi})
            rho = pval = None
            if is_ord and len(set(xs)) >= 2 and len(set(ys)) >= 2:
                st = spearmanr(xs, ys)
                rho, pval = round(float(st.statistic), 4), round(float(st.pvalue), 4)
            nested[arm][fname] = {"levels": levels, "spearman_r": rho, "spearman_p": pval}
    return (nested, csv_rows)


def _bar_ci_panel(ax: Any, scores: dict[str, dict[str, Any]], keys: list[str], labels: dict[str, str], colors: list[str], title: str) -> None:
    if not keys:
        return
    accs = [(scores[k]["overall"]["accuracy"] or 0.0) * 100.0 for k in keys]
    lo = [accs[i] - scores[k]["overall"]["wilson_ci_95"][0] * 100.0 for i, k in enumerate(keys)]
    hi = [scores[k]["overall"]["wilson_ci_95"][1] * 100.0 - accs[i] for i, k in enumerate(keys)]
    bars = ax.bar(np.arange(len(keys)), accs, yerr=[lo, hi], capsize=4, color=colors[: len(keys)], alpha=0.92)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([labels.get(k, k) for k in keys], fontsize=8.5, rotation=12, ha="right")
    ax.set_title(title)
    ax.set_ylim(0, 115)
    for b, k, a, h_e in zip(bars, keys, accs, hi):
        ov = scores[k]["overall"]
        ax.text(b.get_x() + b.get_width() / 2, a + h_e + 2.2, f"{a:.1f}%\n({ov['correct']}/{ov['evaluated']})", ha="center", va="bottom", fontsize=8)


def _plot_figures(fig_dir: Path, p18: dict[str, Any], f180: dict[str, Any], knobs: dict[str, Any], diags: dict[str, dict[str, int]], rep: dict[str, Any]) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    lmap = {"qwen3_vl_4b_instruct_18_qo": "Qwen3-VL 4B\n(Q-Only)", "qwen3_vl_4b_instruct_18_iq": "Qwen3-VL 4B\n(Direct)", "gemini_2_5_flash_strat18": "Gemini 2.5 Flash\n(Direct)", "gemini_3_5_flash_lite_strat18": "Gemini 3.5 Lite\n(Direct LOW)", "m311_18": "M3.11\n(Decomposed)", "qwen3_vl_4b_instruct_180_qo": "Qwen3-VL 4B\n(Q-Only, 180)", "qwen3_vl_4b_instruct_180_iq": "Qwen3-VL 4B\n(Direct, 180)", "m311_180": "M3.11\n(Decomposed, 180)"}
    saved: list[str] = []
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True)
    _bar_ci_panel(axes[0], p18, [k for k in ("qwen3_vl_4b_instruct_18_qo", "qwen3_vl_4b_instruct_18_iq", "gemini_2_5_flash_strat18", "gemini_3_5_flash_lite_strat18", "m311_18") if k in p18], lmap, ["#9aa0a6", "#4285f4", "#34a853", "#fbbc04", "#185abc"], "Paired Stratified Comparison (confirm_v1, n=18)")
    axes[0].set_ylabel("Accuracy (%) ± Wilson 95% CI")
    _bar_ci_panel(axes[1], f180, [k for k in ("qwen3_vl_4b_instruct_180_qo", "qwen3_vl_4b_instruct_180_iq", "m311_180") if k in f180], lmap, ["#9aa0a6", "#4285f4", "#185abc"], "Full Unseen Held-Out Set (confirm_v1, n=180)")
    fig.tight_layout()
    p1 = fig_dir / "fig1_model_comparison.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(str(p1))
    hm_specs = [(t, s) for t, s in (("Qwen3-VL 4B Direct (n=180)", f180.get("qwen3_vl_4b_instruct_180_iq")), ("Gemini 2.5 Flash (n=18)", p18.get("gemini_2_5_flash_strat18")), ("Gemini 3.5 Lite (n=18)", p18.get("gemini_3_5_flash_lite_strat18")), ("M3.11 Decomposed (n=180)", f180.get("m311_180"))) if s]
    if hm_specs:
        fig, axes = plt.subplots(1, len(hm_specs), figsize=(3.6 * len(hm_specs), 4.6), sharey=True)
        for ax, (title, sc) in zip([axes] if len(hm_specs) == 1 else axes, hm_specs):
            mat = np.array([[(sc.get("by_cell", {}).get(f"{tt}/d{d}", {}).get("accuracy") or 0.0) * 100.0 for d in (1, 2, 3)] for tt in TASK_TYPES])
            ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
            ax.set_xticks([0, 1, 2], ["d1", "d2", "d3"])
            ax.set_yticks(range(len(TASK_TYPES)), TASK_TYPES, fontsize=9)
            ax.set_title(title, fontsize=9.5)
            for i in range(len(TASK_TYPES)):
                for j in range(3):
                    ax.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center", color="white" if mat[i, j] > 55 else "black", fontsize=8.5)
        fig.tight_layout()
        p2 = fig_dir / "fig2_task_difficulty_heatmap.png"
        fig.savefig(p2, dpi=200)
        plt.close(fig)
        saved.append(str(p2))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), sharey=True)
    panels = [("difficulty", "Difficulty Level"), ("floors", "Floor Count"), ("blocked_doors", "Blocked Doors (Red X)"), ("one_way", "One-Way Doors"), ("rooms", "Room Count"), ("true_route_bucket", "True Shortest Route")]
    carms = [("qwen3_vl_4b_instruct_180_qo", "Qwen3-VL Q-Only (n=180)", "#9aa0a6", ":o"), ("qwen3_vl_4b_instruct_180_iq", "Qwen3-VL Direct (n=180)", "#4285f4", "-o"), ("gemini_2_5_flash_strat18", "Gemini 2.5 Flash (n=18)", "#34a853", "-s"), ("gemini_3_5_flash_lite_strat18", "Gemini 3.5 Lite (n=18)", "#fbbc04", "-^"), ("m311_180", "M3.11 Decomposed (n=180)", "#185abc", "--D")]
    for ax, (kname, title) in zip(axes.flat, panels):
        for aid, lbl, col, fmt in carms:
            kd = knobs.get(aid, {}).get(kname, {}).get("levels", {})
            if not kd:
                continue
            ks = [v for v in ("1-3_doors", "4-5_doors", "6+_doors", "unreachable") if v in kd] if kname == "true_route_bucket" else sorted(kd, key=lambda x: (float(x) if x.replace(".", "", 1).isdigit() else 999, x))
            ax.plot(range(len(ks)), [(kd[v]["accuracy"] or 0.0) * 100.0 for v in ks], fmt, color=col, label=lbl, lw=1.8, ms=5)
            ax.set_xticks(range(len(ks)), ks, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "fig3_knob_degradation.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved.append(str(p3))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    darms = [k for k in ("qwen3_vl_4b_instruct_180_iq", "gemini_2_5_flash_strat18", "gemini_3_5_flash_lite_strat18") if sum(diags.get(k, {}).values()) > 0]
    if darms:
        cats, bot, cmap, tots = sorted({c for k in darms for c in diags[k]}), np.zeros(len(darms)), plt.get_cmap("tab10"), np.array([sum(diags[k].values()) for k in darms], dtype=float)
        for idx, cat in enumerate(cats):
            pcts = np.array([diags[k].get(cat, 0) / tots[i] * 100.0 for i, k in enumerate(darms)])
            axes[0].bar(np.arange(len(darms)), pcts, bottom=bot, label=cat, color=cmap(idx % 10), alpha=0.9)
            bot += pcts
        axes[0].set_xticks(np.arange(len(darms)), [f"{lmap.get(k, k).replace(chr(10), ' ')}\n(err={int(tots[i])})" for i, k in enumerate(darms)], fontsize=8.5, rotation=10, ha="right")
        axes[0].set_ylim(0, 128)
        axes[0].legend(fontsize=7.5, loc="upper center", ncol=2)
    rkeys = [k for k, v in rep.items() if v.get("status") == "ok"]
    if rkeys:
        xs = np.arange(len(rkeys))
        axes[1].bar(xs - 0.17, [rep[k]["raw_agreement"] * 100.0 for k in rkeys], 0.34, label="Exact Raw Match %", color="#5f6368")
        axes[1].bar(xs + 0.17, [rep[k]["parsed_agreement"] * 100.0 for k in rkeys], 0.34, label="Parsed Answer Match %", color="#1a73e8")
        axes[1].set_xticks(xs, [f"{k} (n={rep[k]['paired_tasks']})" for k in rkeys], fontsize=9)
        axes[1].set_ylim(0, 114)
        axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p4 = fig_dir / "fig4_failure_diagnosis.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    saved.append(str(p4))
    return saved


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def generate_m4_analysis(*, dataset_dir: str | Path = DEFAULT_DATASET_DIR, m4_root: str | Path = DEFAULT_OUT_ROOT, m311_breakdown: str | Path = DEFAULT_M311_BREAKDOWN) -> dict[str, Any]:
    ds_path, root = Path(dataset_dir), Path(m4_root)
    adir = root / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    gt_records = load_tasks(ds_path / "tasks.jsonl")
    gt_by_id = {str(r["id"]): r for r in gt_records}
    facts = {str(r["id"]): _extract_facts(r) for r in gt_records}
    s18_ids = {t.id for t in _select_stratified_18(load_blinded_tasks(ds_path))}
    gt_18 = [r for r in gt_records if str(r["id"]) in s18_ids]
    arms = ("qwen3_vl_4b_instruct_180_iq", "qwen3_vl_4b_instruct_180_qo", "qwen3_vl_4b_instruct_54_repeat", "gemini_2_5_flash_strat18", "gemini_3_5_flash_lite_strat18", "gemini_3_5_flash_54_iq", "gemini_3_flash_iq_54_run1")
    raw_preds = {a: _load_latest_predictions(root / a / "predictions.jsonl") for a in arms if (root / a / "predictions.jsonl").exists()}
    usage = {a: _aggregate_usage(p) for a, p in raw_preds.items()}
    p18: dict[str, Any] = {}
    for src, dst in (("qwen3_vl_4b_instruct_180_qo", "qwen3_vl_4b_instruct_18_qo"), ("qwen3_vl_4b_instruct_180_iq", "qwen3_vl_4b_instruct_18_iq")):
        if src in raw_preds:
            p18[dst] = score_predictions(gt_18, [p for p in raw_preds[src] if str(p["task_id"]) in s18_ids])
    for k in ("gemini_2_5_flash_strat18", "gemini_3_5_flash_lite_strat18"):
        if k in raw_preds:
            p18[k] = score_predictions(gt_18, raw_preds[k])
    f180 = {k: score_predictions(gt_records, raw_preds[k]) for k in ("qwen3_vl_4b_instruct_180_qo", "qwen3_vl_4b_instruct_180_iq") if k in raw_preds}
    for tgt, gt_sub, dst_k in ((p18, gt_18, "m311_18"), (f180, gt_records, "m311_180")):
        sc = _score_m311(Path(m311_breakdown), gt_sub)
        if sc:
            tgt[dst_k] = sc
    partial = {k: score_predictions([r for r in gt_records if str(r["id"]) in {str(p["task_id"]) for p in raw_preds[k] if not p.get("inference_error")}], [p for p in raw_preds[k] if not p.get("inference_error")]) for k in ("gemini_3_5_flash_54_iq", "gemini_3_flash_iq_54_run1") if k in raw_preds}
    pairs = [("gemini_3_5_lite_vs_qwen3_vl_18", p18, "gemini_3_5_flash_lite_strat18", "qwen3_vl_4b_instruct_18_iq"), ("gemini_3_5_lite_vs_gemini_2_5_flash_18", p18, "gemini_3_5_flash_lite_strat18", "gemini_2_5_flash_strat18"), ("gemini_2_5_flash_vs_qwen3_vl_18", p18, "gemini_2_5_flash_strat18", "qwen3_vl_4b_instruct_18_iq"), ("m311_vs_gemini_3_5_lite_18", p18, "m311_18", "gemini_3_5_flash_lite_strat18"), ("m311_vs_gemini_2_5_flash_18", p18, "m311_18", "gemini_2_5_flash_strat18"), ("qwen3_vl_iq_vs_qo_180", f180, "qwen3_vl_4b_instruct_180_iq", "qwen3_vl_4b_instruct_180_qo"), ("m311_vs_qwen3_vl_direct_180", f180, "m311_180", "qwen3_vl_4b_instruct_180_iq")]
    ptests = {n: _paired_comparison(src[a]["records"], src[b]["records"]) for n, src, a, b in pairs if a in src and b in src}
    rep = {"qwen3-vl:4b-instruct": _repeatability(raw_preds["qwen3_vl_4b_instruct_180_iq"], raw_preds["qwen3_vl_4b_instruct_54_repeat"], gt_by_id)} if "qwen3_vl_4b_instruct_180_iq" in raw_preds and "qwen3_vl_4b_instruct_54_repeat" in raw_preds else {}
    knobs, knob_csv = _knob_slices({**{k: v["records"] for k, v in p18.items()}, **{k: v["records"] for k, v in f180.items()}}, gt_by_id, facts)
    diag_counts, diag_rows = {}, []
    for arm, sc in (("gemini_3_5_flash_lite_strat18", p18.get("gemini_3_5_flash_lite_strat18")), ("gemini_2_5_flash_strat18", p18.get("gemini_2_5_flash_strat18")), ("gemini_3_5_flash_54_iq", partial.get("gemini_3_5_flash_54_iq")), ("qwen3_vl_4b_instruct_180_iq", f180.get("qwen3_vl_4b_instruct_180_iq"))):
        if sc is None:
            continue
        pmap, cnts = {str(p["task_id"]): p for p in raw_preds.get(arm, [])}, Counter()
        for row in sc["records"]:
            if not row["is_correct"] and row["state"] != "not_attempted":
                tid = str(row["task_id"])
                cat, det = _diagnose_failure(gt_by_id[tid], row, pmap.get(tid, {}), facts[tid])
                cnts[cat] += 1
                diag_rows.append({"arm": arm, "task_id": tid, "task_type": row["task_type"], "difficulty": f"d{row['difficulty']}", "ground_truth": row["ground_truth"], "predicted": row["predicted"], "state": row["state"], "diagnosis_category": cat, "diagnosis_detail": det, "raw_response_snippet": str(pmap.get(tid, {}).get("raw_response") or "")[:180].replace("\n", " ")})
        diag_counts[arm] = dict(cnts)
    gem_f = [r for r in diag_rows if r["arm"].startswith("gemini_")]
    qwen_f = [r for r in diag_rows if r["arm"] == "qwen3_vl_4b_instruct_180_iq"]
    q_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in qwen_f:
        q_cell[r["task_type"], r["difficulty"]].append(r)
    samp_q = [r for k in sorted(q_cell) for r in q_cell[k][:3]]
    for r in qwen_f:
        if len(gem_f) + len(samp_q) >= 60:
            break
        if r not in samp_q:
            samp_q.append(r)
    sample_60 = gem_f + samp_q
    dfields = ["arm", "task_id", "task_type", "difficulty", "ground_truth", "predicted", "state", "diagnosis_category", "diagnosis_detail", "raw_response_snippet"]
    _write_csv(adir / "knob_sensitivity.csv", ["arm", "factor", "value", "n", "correct", "accuracy", "ci_low", "ci_high"], knob_csv)
    _write_csv(adir / "failure_diagnosis_cases.csv", dfields, diag_rows)
    _write_csv(adir / "failure_sample_60.csv", dfields, sample_60)
    figs = _plot_figures(root / "figures", p18, f180, knobs, diag_counts, rep)
    strip = lambda d: {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in d.items()}
    payload = {"dataset": str(ds_path), "paired_18_summary": strip(p18), "full_180_summary": strip(f180), "partial_cloud_summary": strip(partial), "usage_by_arm": usage, "paired_mcnemar_tests": ptests, "repeatability": rep, "failure_diagnosis_counts": diag_counts, "total_diagnosed_failure_cases": len(diag_rows), "failure_sample_60_count": len(sample_60), "figures": figs}
    (adir / "m4_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (adir / "knob_sensitivity.json").write_text(json.dumps(knobs, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# M4 Multi-Model Evaluation & Knob Failure Analysis (`tasks/confirm_v1/`)", ""]
    for heading, src, m3_key in (("## 1. Paired Stratified Comparison (`stratified_18`: all `6` task types × `3` difficulties)", p18, "m311_18"), ("## 2. Full Held-Out Dataset Comparison (`n=180`, `tasks/confirm_v1/`)", f180, "m311_180")):
        lines.extend([heading, "", "| Arm / Model | Condition | Evaluated | Correct | Accuracy | Wilson 95% CI | Parse Fail | Mean Lat (ms) |", "|---|---|---:|---:|---:|---|---:|---:|"])
        for k, sc in src.items():
            ov = sc["overall"]
            ci = ov.get("wilson_ci_95") or [None, None]
            cond = "question_only" if "_qo" in k else ("neuro-symbolic" if k == m3_key else "image_question")
            lines.append(f"| `{k}` | `{cond}` | {ov['evaluated']}/{ov['total']} | {ov['correct']} | **{ov['accuracy'] * 100:.2f}%** | [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%] | {ov['parse_failures']} | {ov['mean_latency_ms']} |")
        lines.append("")
    if partial:
        lines.extend(["## 3. Quota-Capped Partial Cloud Runs (Gemini Free Tier `20 RPD` Limit)", ""])
        for k, sc in partial.items():
            ov = sc["overall"]
            lines.append(f"- **`{k}`**: `{ov['correct']}/{ov['evaluated']}` (`{ov['accuracy'] * 100:.2f}%`, before hitting HTTP `429` daily free-tier cap)")
        lines.append("")
    lines.extend(["## 4. Paired Exact McNemar Statistical Tests", ""])
    for pn, pt in ptests.items():
        if pt.get("status") == "ok":
            lines.append(f"- **`{pn}`** (`n={pt['n_shared']}`): `{pt['acc_a'] * 100:.2f}%` vs `{pt['acc_b'] * 100:.2f}%` (`delta={pt['delta_pp']:+.2f} pp`, discordant `a_only={pt['a_only_correct']}, b_only={pt['b_only_correct']}`, exact `p={pt['mcnemar']['p_value_exact']}`)")
    lines.extend(["", "## 5. Repeatability (`temperature=0.0`, `seed=42`, Run 1 vs Run 2)", ""])
    for mn, r in rep.items():
        if r.get("status") == "ok":
            lines.append(f"- **`{mn}`** (`n={r['paired_tasks']}`): Raw exact match = `{r['raw_agreement'] * 100:.2f}%`, Parsed answer match = `{r['parsed_agreement'] * 100:.2f}%`, Correctness flips = `{r['flips_correct_to_wrong']} + {r['flips_wrong_to_correct']}`")
    lines.extend(["", "## 6. Deterministic Failure Diagnosis Summary", ""])
    for an, cnts in diag_counts.items():
        lines.append(f"- **`{an}`** (`{sum(cnts.values())}` incorrect/failed): {', '.join(f'`{c}`: {n}' for c, n in sorted(cnts.items(), key=lambda x: -x[1]))}")
    lines.extend(["", "## 7. Key Knob Insights (`tasks/confirm_v1/`, `n=180` Direct vs `M3.11`)", ""])
    fmt_lvls = lambda arm, kn: ", ".join(f"{lv}: {v['accuracy'] * 100:.1f}% (n={v['n']})" for lv, v in knobs.get(arm, {}).get(kn, {}).get("levels", {}).items())
    for kn in ("difficulty", "floors", "blocked_doors", "one_way", "blocked_shortcut_trap", "oneway_shortcut_trap"):
        lines.append(f"- **`{kn}`** — Qwen-180: [{fmt_lvls('qwen3_vl_4b_instruct_180_iq', kn)}] | Gemini 3.5 Lite-18: [{fmt_lvls('gemini_3_5_flash_lite_strat18', kn)}] | M3.11-180: [{fmt_lvls('m311_180', kn)}]")
    lines.extend(["", "## 8. Figures & Data Tables", "", "- `figures/fig1_model_comparison.png`", "- `figures/fig2_task_difficulty_heatmap.png`", "- `figures/fig3_knob_degradation.png`", "- `figures/fig4_failure_diagnosis.png`", "- `analysis/m4_summary.json`", "- `analysis/knob_sensitivity.csv` & `analysis/knob_sensitivity.json`", "- `analysis/failure_diagnosis_cases.csv` & `analysis/failure_sample_60.csv`", ""])
    (root / "M4_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def run_demo(*, dataset_dir: str | Path = DEFAULT_DATASET_DIR, m4_root: str | Path = DEFAULT_OUT_ROOT, m311_csv: str | Path = DEFAULT_M311_BREAKDOWN, task_ids: tuple[str, ...] = DEFAULT_CASE_IDS, render_figure: bool = False, figure_out: str | Path | None = None, live_ollama: bool = False, ollama_model: str = "qwen3-vl:4b-instruct") -> dict[str, Any]:
    ds_path, root = Path(dataset_dir), Path(m4_root)
    gt_by_id = {str(r["id"]): r for r in load_tasks(ds_path / "tasks.jsonl")}
    blinded = {b.id: b for b in load_blinded_tasks(ds_path)}
    load_arm = lambda p: {str(r["task_id"]): r for r in _load_latest_predictions(p)} if p.exists() else {}
    q_qo, q_iq = load_arm(root / "qwen3_vl_4b_instruct_180_qo" / "predictions.jsonl"), load_arm(root / "qwen3_vl_4b_instruct_180_iq" / "predictions.jsonl")
    g25, g35 = load_arm(root / "gemini_2_5_flash_strat18" / "predictions.jsonl"), load_arm(root / "gemini_3_5_flash_lite_strat18" / "predictions.jsonl")
    if Path(m311_csv).exists():
        with Path(m311_csv).open("r", encoding="utf-8") as handle:
            m311_m = {str(r["task_id"]): r for r in csv.DictReader(handle)}
    else:
        m311_m = {}
    live = OllamaEvaluator(model=ollama_model, temperature=0.0, seed=42, num_ctx=8192, max_tokens=512) if live_ollama else None
    cases = []
    for tid in task_ids:
        rec = gt_by_id[tid]
        img_p = ds_path / str(rec["image"])
        nx_ans = solve(SceneSpec.model_validate(rec["spec"]), rec["task_type"], rec["query"])
        cases.append({"task_id": tid, "task_type": rec["task_type"], "difficulty": f"d{rec['difficulty']}", "question": rec["question"], "image_path": str(img_p), "image_sha256_verified": sha256_file(img_p) == rec["image_sha256"], "ground_truth": rec["answer"], "networkx_live_answer": nx_ans, "solver_verified": nx_ans == rec["answer"], "predictions": {"qwen_qo": q_qo.get(tid, {}).get("parsed_answer"), "qwen_direct": q_iq.get(tid, {}).get("parsed_answer"), "gemini_2_5_flash": g25.get(tid, {}).get("parsed_answer"), "gemini_3_5_flash_lite": g35.get(tid, {}).get("parsed_answer"), "m311_decomposed": m311_m.get(tid, {}).get("pred"), "live_ollama": live.infer(blinded[tid]).raw_text if live else None}})
    fig_path = Path(figure_out) if figure_out else (root / "figures" / "fig5_case_studies.png")
    if render_figure:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 5.4))
        for ax, c in zip([axes] if len(cases) == 1 else axes, cases):
            with Image.open(c["image_path"]) as im:
                ax.imshow(im)
            ax.axis("off")
            p = c["predictions"]
            ax.set_title(f"{c['task_id']} ({c['task_type']}, {c['difficulty']})\nTrue NetworkX Answer: {c['ground_truth']}", fontsize=10, fontweight="bold", pad=8)
            ax.text(0.5, -0.06, f"Blind Q-Only: {p['qwen_qo']} | Qwen3-VL: {p['qwen_direct']}\nGemini 2.5: {p['gemini_2_5_flash']} | Gemini 3.5 Lite: {p['gemini_3_5_flash_lite']}\nM3.11 Decomposed: {p['m311_decomposed']}", transform=ax.transAxes, ha="center", va="top", fontsize=8.3, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#dadce0"})
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.22)
        fig.savefig(fig_path, dpi=200)
        plt.close(fig)
    return {"dataset_dir": str(ds_path), "cases": cases, "figure_path": str(fig_path) if render_figure else None}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="M4 benchmark, analysis, and demo CLI")
    p.add_argument("cmd", choices=("select", "run-local", "run-cloud", "analyze", "demo"))
    p.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--m311-csv", default=str(DEFAULT_M311_BREAKDOWN))
    p.add_argument("--render-figure", action="store_true")
    p.add_argument("--live-ollama", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "select":
        p54, p18 = build_stratified_selections(args.dataset, args.out_root)
        print(json.dumps({"selection_54": str(p54), "selection_18": str(p18)}))
    elif args.cmd == "run-local":
        print(json.dumps(run_local_suite(args.dataset, args.out_root), indent=2))
    elif args.cmd == "run-cloud":
        print(json.dumps(run_cloud_suite(args.dataset, args.out_root), indent=2))
    elif args.cmd == "analyze":
        res = generate_m4_analysis(dataset_dir=args.dataset, m4_root=args.out_root, m311_breakdown=args.m311_csv)
        print(json.dumps({"paired_18_arms": list(res["paired_18_summary"]), "full_180_arms": list(res["full_180_summary"]), "figures": res["figures"]}, indent=2))
    else:
        print(json.dumps(run_demo(dataset_dir=args.dataset, m4_root=args.out_root, m311_csv=args.m311_csv, render_figure=args.render_figure, live_ollama=args.live_ollama), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
