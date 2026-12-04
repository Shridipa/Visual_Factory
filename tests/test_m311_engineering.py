"""M3.11 Engineering Verification Tests: Separated Doorway ROIs, Validation Gate, and Metrics."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from eval.m311 import (
    CanonicalGraph,
    assemble_and_validate_m311_panels,
    compute_strict_answer_correctness,
    compute_unconditional_oneway_stats,
    dispatch_solver_with_integrity_gate,
    extract_doorway_channels_from_panel,
    parse_separated_doorway_observations,
    segment_floor_panels,
    validate_graph_dict_strict,
)

PILOT_V2_DIR = Path("tasks/pilot_v2")


def _base_valid_graph_dict() -> dict:
    return {
        "floors": [{"floor_index": 0, "floor_label": "Floor 0"}],
        "rooms": [
            {"floor_index": 0, "room_label": "A"},
            {"floor_index": 0, "room_label": "B"},
        ],
        "doors": [
            {"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "both", "state": "open"}
        ],
        "exits": [{"exit_id": "E1", "floor_index": 0, "room_label": "B", "state": "open"}],
        "stairs": [],
    }


def test_doorway_channel_separation_on_horizontal_d3_and_vertical_doors() -> None:
    tasks = {r["id"]: r for r in (json.loads(l) for l in (PILOT_V2_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

    # 1. Horizontal open D3 doorway (fp-crit-0064 caused false blocked in M3.9)
    pan_crit = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-crit-0064"]["image"]))[0].image
    _, chs_crit = extract_doorway_channels_from_panel(pan_crit, floor_index=0)
    assert len(chs_crit) >= 3
    horiz_open = [c for c in chs_crit if c.geometry_orientation == "horizontal_wall" and c.visual_evidence["red_px"] == 0]
    assert horiz_open, "Expected horizontal open doorway on fp-crit-0064"
    ch = horiz_open[0]
    assert ch.badge_crop.size != ch.blocked_crop.size
    assert ch.visual_evidence["red_px"] == 0
    assert ch.visual_evidence["blue_px"] == 0
    # Crop hashes exist across all separated channels
    hashes = ch.visual_evidence["crop_hashes"]
    assert len({hashes["badge_sha256"], hashes["blocked_sha256"], hashes["geometry_sha256"]}) >= 2

    # 2. Vertical open doorway (fp-route-0011)
    pan_route = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-route-0011"]["image"]))[0].image
    _, chs_route = extract_doorway_channels_from_panel(pan_route, floor_index=0)
    vert_open = [c for c in chs_route if c.geometry_orientation == "vertical_wall" and c.visual_evidence["blue_px"] == 0]
    assert vert_open
    assert vert_open[0].visual_evidence["red_px"] == 0

    # 3. Red-X blocked doorway (fp-route-0030)
    pan_blk = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-route-0030"]["image"]))[0].image
    _, chs_blk = extract_doorway_channels_from_panel(pan_blk, floor_index=0)
    blk_chs = [c for c in chs_blk if c.visual_evidence["red_px"] > 100]
    assert blk_chs, "Expected red-X evidence in fp-route-0030 blocked doorway"
    assert blk_chs[0].visual_evidence["blocked_bg_px"] > 50

    # 4. One-way doorway arrow evidence in BOTH directions (side_a / b_to_a on fp-oneway-0121, side_b / a_to_b on fp-oneway-0122)
    pan_ow1 = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-oneway-0121"]["image"]))[0].image
    _, chs_ow1 = extract_doorway_channels_from_panel(pan_ow1, floor_index=0)
    ow1 = [c for c in chs_ow1 if c.visual_evidence["blue_px"] > 50]
    assert ow1 and ow1[0].visual_evidence["blue_side_a_px"] > 50 and ow1[0].visual_evidence["blue_side_b_px"] < 20
    obs_ow1 = parse_separated_doorway_observations(
        door_ch=ow1[0],
        badge_raw='{"door_id":"D2","uncertain":false}',
        blocked_raw='{"blocked_state":"open"}',
        arrow_raw='{"direction":"pointing_left"}',
        enforce_evidence_consistency=True,
    )
    assert obs_ow1["direction_state"] == "b_to_a"

    pan_ow2 = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-oneway-0122"]["image"]))[0].image
    _, chs_ow2 = extract_doorway_channels_from_panel(pan_ow2, floor_index=0)
    ow2 = [c for c in chs_ow2 if c.visual_evidence["blue_px"] > 50]
    assert ow2 and ow2[0].visual_evidence["blue_side_b_px"] > 50 and ow2[0].visual_evidence["blue_side_a_px"] < 20
    obs_ow2 = parse_separated_doorway_observations(
        door_ch=ow2[0],
        badge_raw='{"door_id":"D1","uncertain":false}',
        blocked_raw='{"blocked_state":"open"}',
        arrow_raw='{"direction":"pointing_right"}',
        enforce_evidence_consistency=True,
    )
    assert obs_ow2["direction_state"] == "a_to_b"

    # 5. Purple staircase S# icon near open doorway must NEVER trigger false blue_px arrow evidence
    pan_multi = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-multi-0178"]["image"]))[0].image
    _, chs_multi = extract_doorway_channels_from_panel(pan_multi, floor_index=0)
    assert chs_multi and all(c.visual_evidence["blue_px"] == 0 for c in chs_multi)


def test_uncertain_observation_never_promoted_to_blocked_or_oneway() -> None:
    tasks = {r["id"]: r for r in (json.loads(l) for l in (PILOT_V2_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    pan = segment_floor_panels(Image.open(PILOT_V2_DIR / tasks["fp-crit-0064"]["image"]))[0].image
    _, chs = extract_doorway_channels_from_panel(pan, floor_index=0)
    open_ch = next(c for c in chs if c.visual_evidence["red_px"] == 0 and c.visual_evidence["blue_px"] == 0)

    # Hallucinated "blocked" and "pointing_right" without pixel evidence -> coerced to "uncertain", never positive
    obs = parse_separated_doorway_observations(
        door_ch=open_ch,
        badge_raw='{"door_id":"D3","uncertain":false}',
        blocked_raw='{"blocked_state":"blocked"}',
        arrow_raw='{"direction":"pointing_right"}',
        enforce_evidence_consistency=True,
    )
    assert obs["door_id"] == "D3"
    assert obs["blocked_state"] == "uncertain"
    assert obs["direction_state"] == "uncertain"
    assert any("contradiction_blocked_vlm_with_red_px" in n for n in obs["visual_evidence"]["consistency_notes"])
    assert any("contradiction_oneway_vlm_with_blue_px" in n for n in obs["visual_evidence"]["consistency_notes"])


def test_structural_validation_blocks_all_invalid_graph_classes_and_allows_valid() -> None:
    # 1. Valid baseline graph reaches solver cleanly
    valid_rep = validate_graph_dict_strict(_base_valid_graph_dict())
    assert valid_rep.can_solve is True
    called = {"count": 0}

    def spy_solver(g, tt, q):
        called["count"] += 1
        return 1, True, None

    res_ok = dispatch_solver_with_integrity_gate(
        valid_rep,
        task_type="shortest_route",
        question="What is the minimum number of doors from Room A to Exit E1?",
        solver_fn=spy_solver,
    )
    assert res_ok["solver_executed"] is True
    assert called["count"] == 1
    credit = compute_strict_answer_correctness(report=valid_rep, dispatch_res=res_ok, gt_answer=1, answer_type="int")
    assert credit["strict_e2e_correct"] is True

    # Helper to assert invalid graph never calls solver and never gets answer credit
    def _assert_blocked(raw: dict, expected_err_substr: str) -> None:
        rep = validate_graph_dict_strict(raw)
        assert rep.can_solve is False, f"Expected invalid graph for {expected_err_substr}"
        assert any(expected_err_substr in e for e in rep.errors), f"Missing {expected_err_substr} in {rep.errors}"
        assert rep.debug_graph is not None  # preserved for debugging
        prev_calls = called["count"]
        res = dispatch_solver_with_integrity_gate(
            rep,
            task_type="shortest_route",
            question="What is the minimum number of doors from Room A to Exit E1?",
            solver_fn=spy_solver,
        )
        assert called["count"] == prev_calls, "Solver must NEVER be invoked on invalid graph"
        assert res["solver_executed"] is False
        assert res["status"] == "invalid_graph_blocked"
        cr = compute_strict_answer_correctness(report=rep, dispatch_res=res, gt_answer=1, answer_type="int")
        assert cr["strict_e2e_correct"] is False

    # Case 1: Duplicate door IDs
    g1 = _base_valid_graph_dict()
    g1["doors"].append({"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "both", "state": "open"})
    _assert_blocked(g1, "duplicate_door_id:D1")

    # Case 2: Invalid room endpoints
    g2 = _base_valid_graph_dict()
    g2["doors"][0]["room_b"] = "Z"
    _assert_blocked(g2, "unknown_door_room:D1:0:Z")

    # Case 3: Missing floor references
    g3 = _base_valid_graph_dict()
    g3["rooms"].append({"floor_index": 2, "room_label": "C"})
    _assert_blocked(g3, "missing_floor_ref_room:2:C")

    # Case 4: Duplicate staircase connectors
    g4 = _base_valid_graph_dict()
    g4["floors"].append({"floor_index": 1, "floor_label": "Floor 1"})
    g4["rooms"].append({"floor_index": 1, "room_label": "C"})
    g4["stairs"] = [
        {"stair_id": "S1", "from_room": "B", "from_floor": 0, "to_room": "C", "to_floor": 1, "direction": "both", "state": "open"},
        {"stair_id": "S2", "from_room": "B", "from_floor": 0, "to_room": "C", "to_floor": 1, "direction": "both", "state": "open"},
    ]
    _assert_blocked(g4, "duplicate_stair_connection:S2")

    # Case 5: Invalid one-way direction value (must NOT coerce to both!)
    g5 = _base_valid_graph_dict()
    g5["doors"][0]["direction"] = "uncertain"
    _assert_blocked(g5, "uncertain_door_direction:D1:uncertain")

    # Case 6: Self-loop edge
    g6 = _base_valid_graph_dict()
    g6["doors"][0]["room_b"] = "A"
    _assert_blocked(g6, "self_loop_door:D1:A")

    # Case 7: Missing required graph nodes (too few rooms / missing exits)
    g7 = _base_valid_graph_dict()
    g7["exits"] = []
    _assert_blocked(g7, "missing_exits")

    # Case 8: Invalid blocked-door reference (in metadata list & queried blocked door)
    g8 = _base_valid_graph_dict()
    g8["blocked_doors"] = ["D99"]
    _assert_blocked(g8, "invalid_blocked_door_ref:D99")

    # Also test invalid queried blocked_door on structurally valid graph
    res_bad_blk = dispatch_solver_with_integrity_gate(
        valid_rep,
        task_type="blocked_door",
        question="If Door D99 is blocked and cannot be used, can a person starting in Room A still reach Exit E1? Answer Yes or No.",
        solver_fn=spy_solver,
    )
    assert res_bad_blk["solver_executed"] is False
    assert res_bad_blk["status"] == "invalid_blocked_door_reference"


def test_assemble_m311_panels_duplicate_stair_same_floor_and_uncertain_blocked() -> None:
    panels = [
        {
            "floor_index": 0,
            "rooms": [{"cid": 1, "room_letter": "A"}, {"cid": 2, "room_letter": "B"}],
            "doors": [
                {"door_id": "D1", "c1": 1, "c2": 2, "blocked_state": "uncertain", "direction_state": "both", "parse_ok": True}
            ],
            "exits": [{"cid": 2, "exit_id": "E1", "state": "open"}],
            "stairs": [{"cid": 1, "stair_id": "S1", "state": "open"}, {"cid": 2, "stair_id": "S1", "state": "open"}],
        },
        {
            "floor_index": 1,
            "rooms": [{"cid": 3, "room_letter": "C"}],
            "doors": [],
            "exits": [],
            "stairs": [],
        },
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
            # FP pointing_right on bidirectional D1!
            {"door_id": "D1", "floor_index": 0, "room_a": "A", "room_b": "B", "direction": "a_to_b", "state": "open"},
            # Exact match on D2!
            {"door_id": "D2", "floor_index": 0, "room_a": "B", "room_b": "C", "direction": "a_to_b", "state": "open"},
            # Dropped arrow on D3!
            {"door_id": "D3", "floor_index": 0, "room_a": "A", "room_b": "C", "direction": "both", "state": "open"},
        ],
        exits=[{"exit_id": "E1", "room_label": "C", "floor_index": 0, "state": "open"}],
        stairs=[],
    )
    ow = compute_unconditional_oneway_stats(pred, gt)
    assert ow["tp"] == 1
    assert ow["fp"] == 1
    assert ow["fn"] == 1
    assert ow["fp_on_bidirectional_doors"] == 1
    assert ow["dropped_arrow"] == 1
    assert ow["reversed"] == 0
    assert ow["precision"] == 0.5
    assert ow["recall"] == 0.5
    assert ow["confusion_matrix"]["bidirectional"]["a_to_b"] == 1
    assert ow["confusion_matrix"]["a_to_b"]["a_to_b"] == 1
    assert ow["confusion_matrix"]["b_to_a"]["bidirectional"] == 1


def test_m311_end_to_end_pipeline_offline_smoke_and_blinded_contract(tmp_path: Path) -> None:
    from eval.clients import InferenceResult
    from eval.m311 import run_m311_dataset_eval

    class FakeState:
        def __init__(self) -> None:
            self.room_idx = 0
            self.door_idx = 0

    state = FakeState()

    class FakeEv:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def infer_prompt(self, *, prompt_text: str, image_path=None, image_bytes=None):
            assert image_bytes is not None
            if self.kind == "room":
                state.room_idx += 1
                lbl = chr(ord("A") + (state.room_idx - 1) % 26)
                txt = json.dumps({"room_letter": lbl})
            elif self.kind == "badge":
                state.door_idx += 1
                txt = json.dumps({"door_id": f"D{state.door_idx}", "uncertain": False})
            elif self.kind == "blocked":
                txt = json.dumps({"blocked_state": "open"})
            elif self.kind == "arrow":
                txt = json.dumps({"direction": "none"})
            elif self.kind == "stair":
                txt = json.dumps({"stair_id": "S1", "state": "open"})
            else:
                # Reset room/door numbering cleanly at the end of a single-floor task
                state.room_idx = 0
                state.door_idx = 0
                txt = json.dumps({"exit_id": "E1", "state": "open"})
            return InferenceResult(
                raw_text=txt,
                latency_ms=1.0,
                attempts=1,
                prompt_tokens=10,
                candidates_tokens=5,
                total_tokens=15,
                response_structure={"ollama_telemetry": {"logprobs": [{"token": "x", "logprob": -0.05}]}},
            )

    evs = {
        "room": FakeEv("room"),
        "badge": FakeEv("badge"),
        "blocked": FakeEv("blocked"),
        "arrow": FakeEv("arrow"),
        "stair": FakeEv("stair"),
        "exit": FakeEv("exit"),
    }
    out = run_m311_dataset_eval(
        dataset_dir=PILOT_V2_DIR,
        pred_path=tmp_path / "preds.jsonl",
        evaluators=evs,
        max_tasks=2,
    )
    assert out["overall"]["total"] == 2
    assert out["overall"]["structural_valid"] == 2
    assert out["overall"]["solver_executed"] == 2
    saved_lines = (tmp_path / "preds.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved_lines) == 2
    rec0 = json.loads(saved_lines[0])
    d0 = rec0["panels"][0]["doors"][0]
    for req_field in ("door_id", "endpoint_a", "endpoint_b", "geometry_orientation", "blocked_state", "direction_state", "visual_evidence", "confidence"):
        assert req_field in d0
    assert d0["confidence"] is not None


def test_m311_deliverables_confirmation_uniqueness_and_frozen_integrity() -> None:
    res_dir = Path("results/m3_11")
    required = [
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
    ]
    for name in required:
        assert (res_dir / name).exists(), f"Missing M3.11 deliverable: {name}"
    assert (res_dir / "doorway_visual_atlas").is_dir()
    assert len(list((res_dir / "doorway_visual_atlas").glob("*.png"))) >= 16

    s = json.loads((res_dir / "m311_summary.json").read_text(encoding="utf-8"))
    assert s["development"]["overall"]["strict_e2e_correct"] == 180
    assert s["development"]["overall"]["exact_graph_matches"] == 180
    assert s["confirmation"]["overall"]["total"] == 180
    assert s["datasets"]["confirmation"]["image_overlap_with_pilot_v2"] == 0
    assert s["datasets"]["confirmation"]["verify_ok"] is True


def test_question_parser_solver_and_roi_extractor_match_all_180_pilot_v2_tasks() -> None:
    from eval.core import load_jsonl
    from eval.m311 import (
        canonicalize_scene_spec,
        extract_panel_rois_m38b,
        parse_query_from_question,
        score_graph_perception,
        solve_from_extracted_graph,
    )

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
        assert executable is True, f"{rec['id']} solver error: {err}"
        assert pred == rec["answer"], f"{rec['id']}: got {pred!r}, expected {rec['answer']!r}"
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



