from __future__ import annotations

import io
import json
from typing import Any

from PIL import Image, ImageDraw

from eval.m311 import (
    assemble_and_validate_m311_panels,
    dispatch_solver_with_integrity_gate,
)
from factory.dataset import build_task
from factory.difficulty import load_difficulty_config
from factory.render import (
    compute_door_badge_layout,
    door_symbol_info,
    floor_offsets,
    verify_rendered_evidence,
)
from factory.solvers import solve as solve_primary
from factory.solvers_alt import solve as solve_alternative
from factory.validate_ml import validate_task

_CONFIG = load_difficulty_config()


def _valid_panel_fixture() -> list[dict[str, Any]]:
    return [
        {
            "floor_index": 0,
            "rooms": [{"cid": 0, "room_letter": "A"}, {"cid": 1, "room_letter": "B"}],
            "doors": [
                {
                    "door_id": "D1",
                    "endpoint_a": "A",
                    "endpoint_b": "B",
                    "blocked_state": "open",
                    "direction_state": "both",
                    "parse_ok": True,
                }
            ],
            "exits": [{"exit_id": "E1", "room_label": "B", "floor_index": 0, "state": "open"}],
            "stairs": [],
        }
    ]


def _check_solver_disagreement_mutant() -> dict[str, Any]:
    rec, spec, payload = build_task(
        task_type="shortest_route",
        difficulty=1,
        seed=101,
        scene_id="fp-mut-solver",
        difficulty_config=_CONFIG,
    )
    primary = solve_primary(spec, rec["task_type"], rec["query"])
    alt = solve_alternative(spec, rec["task_type"], rec["query"])
    mutated_val = validate_task(
        spec=spec,
        task_type=rec["task_type"],
        query=rec["query"],
        question=rec["question"],
        primary=int(primary) + 1,
        alternative=alt,
        answer=rec["answer"],
        answer_type=rec["answer_type"],
        image_sha256=rec["image_sha256"],
        image_bytes=payload,
    )
    failed = [c["name"] for c in mutated_val["checks"] if not c["passed"]]
    killed = (not mutated_val["passed"]) and ("independent_solvers_agree" in failed)
    return {"mutant": "solver_disagreement", "baseline_passed": rec["validation"]["passed"], "killed": killed, "failed_checks": failed}


def _check_door_badge_erase_mutant() -> dict[str, Any]:
    rec, spec, payload = build_task(
        task_type="shortest_route",
        difficulty=1,
        seed=101,
        scene_id="fp-mut-badge",
        difficulty_config=_CONFIG,
    )
    with Image.open(io.BytesIO(payload)) as im:
        img = im.convert("RGB")
    baseline = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    offsets = floor_offsets(spec)
    badges, _ = compute_door_badge_layout(spec)
    door = next(d for d in spec.doors if d.kind == "internal")
    ox, oy = offsets[door.floor]
    bx0, by0, bx1, by1 = badges[door.id].badge_box
    ImageDraw.Draw(img).rectangle((bx0 + ox, by0 + oy, bx1 + ox, by1 + oy), fill=(255, 255, 255))
    mutated = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    killed = baseline["passed"] and (not mutated["passed"])
    return {"mutant": "erased_door_badge", "baseline_passed": baseline["passed"], "killed": killed, "issues": mutated["issues"]}


def _check_blocked_red_x_erase_mutant() -> dict[str, Any]:
    rec, spec, payload = build_task(
        task_type="shortest_route",
        difficulty=2,
        seed=202,
        scene_id="fp-mut-blocked",
        difficulty_config=_CONFIG,
    )
    blocked_door = next(d for d in spec.doors if d.kind == "internal" and d.state == "blocked")
    with Image.open(io.BytesIO(payload)) as im:
        img = im.convert("RGB")
    baseline = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    ox, oy = floor_offsets(spec)[blocked_door.floor]
    gx0, gy0, gx1, gy1 = door_symbol_info(spec)[blocked_door.id].gap_box
    ImageDraw.Draw(img).rectangle((gx0 + ox, gy0 + oy, gx1 + ox, gy1 + oy), fill=(255, 255, 255))
    mutated = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    killed = baseline["passed"] and (not mutated["passed"]) and any("missing_blocked_indicator_pixels" in i for i in mutated["issues"])
    return {"mutant": "erased_blocked_red_x", "baseline_passed": baseline["passed"], "killed": killed, "issues": mutated["issues"]}


def _check_oneway_arrow_erase_mutant() -> dict[str, Any]:
    rec, spec, payload = build_task(
        task_type="one_way_doors",
        difficulty=2,
        seed=303,
        scene_id="fp-mut-oneway",
        difficulty_config=_CONFIG,
    )
    ow_door = next(d for d in spec.doors if d.is_one_way)
    with Image.open(io.BytesIO(payload)) as im:
        img = im.convert("RGB")
    baseline = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    ox, oy = floor_offsets(spec)[ow_door.floor]
    probe = door_symbol_info(spec)[ow_door.id].arrow_probe_dst
    assert probe is not None
    ImageDraw.Draw(img).rectangle((probe[0] + ox, probe[1] + oy, probe[2] + ox, probe[3] + oy), fill=(255, 255, 255))
    mutated = verify_rendered_evidence(spec, img, task_type=rec["task_type"], query=rec["query"])
    killed = baseline["passed"] and (not mutated["passed"]) and any("missing_or_misdirected_one_way_arrow" in i for i in mutated["issues"])
    return {"mutant": "erased_oneway_arrow", "baseline_passed": baseline["passed"], "killed": killed, "issues": mutated["issues"]}


def _check_answer_leakage_mutant() -> dict[str, Any]:
    rec, spec, payload = build_task(
        task_type="shortest_route",
        difficulty=1,
        seed=101,
        scene_id="fp-mut-leak",
        difficulty_config=_CONFIG,
    )
    primary = solve_primary(spec, rec["task_type"], rec["query"])
    alt = solve_alternative(spec, rec["task_type"], rec["query"])
    leaked_q = f"{rec['question']} (Expected value: {rec['answer']})"
    mutated_val = validate_task(
        spec=spec,
        task_type=rec["task_type"],
        query=rec["query"],
        question=leaked_q,
        primary=primary,
        alternative=alt,
        answer=rec["answer"],
        answer_type=rec["answer_type"],
        image_sha256=rec["image_sha256"],
        image_bytes=payload,
    )
    failed = [c["name"] for c in mutated_val["checks"] if not c["passed"]]
    killed = (not mutated_val["passed"]) and ("no_answer_leakage" in failed)
    return {"mutant": "prompt_answer_leakage", "baseline_passed": rec["validation"]["passed"], "killed": killed, "failed_checks": failed}


def _check_m311_integrity_gate_mutant() -> dict[str, Any]:
    q_route = "What is the minimum number of doors to travel from Room A to Exit E1?"
    base_report = assemble_and_validate_m311_panels(_valid_panel_fixture())
    base_disp = dispatch_solver_with_integrity_gate(base_report, task_type="shortest_route", question=q_route)

    self_loop_panels = _valid_panel_fixture()
    self_loop_panels[0]["doors"][0]["endpoint_b"] = "A"
    loop_report = assemble_and_validate_m311_panels(self_loop_panels)
    loop_disp = dispatch_solver_with_integrity_gate(loop_report, task_type="shortest_route", question=q_route)

    bad_ref_disp = dispatch_solver_with_integrity_gate(
        base_report,
        task_type="blocked_door",
        question="If Door D99 is blocked, can a person starting in Room A reach Exit E1?",
    )
    baseline_ok = base_report.can_solve and base_disp["solver_executed"] and base_disp["answer"] == 2
    killed = baseline_ok and (not loop_report.can_solve) and (not loop_disp["solver_executed"]) and (loop_disp["answer"] is None) and (not bad_ref_disp["solver_executed"]) and bad_ref_disp["status"] == "invalid_blocked_door_reference"
    return {"mutant": "m311_corrupt_graph_and_ref", "baseline_passed": baseline_ok, "killed": killed, "loop_status": loop_disp["status"], "bad_ref_status": bad_ref_disp["status"]}


def run_mutation_suite() -> dict[str, Any]:
    results = [
        _check_solver_disagreement_mutant(),
        _check_door_badge_erase_mutant(),
        _check_blocked_red_x_erase_mutant(),
        _check_oneway_arrow_erase_mutant(),
        _check_answer_leakage_mutant(),
        _check_m311_integrity_gate_mutant(),
    ]
    killed = sum(1 for r in results if r["killed"])
    return {"total_mutants": len(results), "killed": killed, "mutation_score": round(killed / len(results), 4), "results": results}


def test_mutation_suite_kills_all_injected_defects() -> None:
    report = run_mutation_suite()
    assert report["killed"] == report["total_mutants"] == 6, report


if __name__ == "__main__":
    summary = run_mutation_suite()
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["killed"] == summary["total_mutants"] else 1)
