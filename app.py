from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

from eval.benchmark import DEFAULT_CASE_IDS, run_demo
from eval.clients import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_CHAT_URL,
    GeminiEvaluator,
    InferenceResult,
    OllamaEvaluator,
    OpenRouterEvaluator,
)
from eval.core import BlindedTask, build_prompt_text, parse_answer
from eval.m311 import (
    assemble_and_validate_m311_panels,
    dispatch_solver_with_integrity_gate,
    extract_doorway_channels_from_panel,
    segment_floor_panels,
)
from factory.dataset import build_task, load_tasks, sha256_hex, verify_dataset
from factory.difficulty import load_difficulty_config, resolve_knobs
from factory.generators import RejectTask
from factory.render import render_png_bytes
from factory.solvers import solve as solve_primary
from factory.solvers_alt import solve as solve_alternative
from factory.spec import TASK_TYPES, Door, SceneSpec
from factory.templates import AnswerFormatError, answer_type_for, format_answer
from factory.validate_ml import validate_task

ROOT = Path(__file__).resolve().parent
PILOT_DIR = ROOT / "tasks" / "pilot_v2"
CONFIRM_DIR = ROOT / "tasks" / "confirm_v1"
M311_DIR = ROOT / "results" / "m3_11"
M4_DIR = ROOT / "results" / "m4_multi_model"
FIGURES_DIR = M4_DIR / "figures"
ANALYSIS_DIR = M4_DIR / "analysis"

GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
)
OPENROUTER_MODELS = (
    DEFAULT_OPENROUTER_MODEL,
    "google/gemini-2.5-flash",
    "qwen/qwen2.5-vl-72b-instruct",
)


@st.cache_data(show_spinner=False)
def load_json_file(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_file(path_str: str) -> pd.DataFrame:
    return pd.read_csv(Path(path_str))


@st.cache_data(show_spinner=False)
def load_confirm_records() -> list[dict[str, Any]]:
    return load_tasks(CONFIRM_DIR / "tasks.jsonl")


@st.cache_data(show_spinner=False, ttl=30)
def probe_local_ollama(base_url: str = DEFAULT_OLLAMA_BASE_URL) -> tuple[bool, list[str]]:
    """Probe the loopback Ollama endpoint quickly without stalling cloud startups."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=0.6)
        if resp.status_code != 200:
            return False, []
        models = [str(m.get("name") or m.get("model")) for m in (resp.json() or {}).get("models") or [] if m.get("name") or m.get("model")]
        return True, models
    except (httpx.HTTPError, OSError, ValueError):
        return False, []


def _get_secret_or_env(name: str) -> str:
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(name, "")).strip()
    except (OSError, RuntimeError, AttributeError, KeyError, FileNotFoundError):
        return ""


def _resolve_live_vlm_config(ollama_available: bool, ollama_models: list[str]) -> dict[str, Any]:
    """Render sidebar VLM controls while isolating user BYOK keys from global env."""
    st.sidebar.header("Live VLM Runner")
    st.sidebar.caption(
        "Evaluated VLMs only ever see `BlindedTask` (PNG + question). Keys entered here remain in session memory only."
    )
    providers = ["Off (Deterministic Solvers Only)", "Gemini API", "OpenRouter API"]
    if ollama_available:
        providers.append("Local Ollama (127.0.0.1)")
    provider = st.sidebar.selectbox("Live VLM Provider", providers, index=0)

    cfg: dict[str, Any] = {"provider": provider, "model": "", "api_key": "", "thinking_level": "LOW", "temperature": 0.0, "seed": 42}
    if provider == "Gemini API":
        cfg["model"] = st.sidebar.selectbox("Gemini Model", GEMINI_MODELS, index=0)
        cfg["thinking_level"] = st.sidebar.selectbox("Thinking Level", ("LOW", "MEDIUM", "HIGH", "NONE"), index=0)
        byok = st.sidebar.text_input("GEMINI_API_KEY (optional if set on host)", type="password", key="byok_gemini")
        cfg["api_key"] = byok.strip() or _get_secret_or_env("GEMINI_API_KEY") or _get_secret_or_env("GOOGLE_API_KEY")
        st.sidebar.caption("Key status: " + ("Configured" if cfg["api_key"] else "Enter API key to enable live calls"))
    elif provider == "OpenRouter API":
        cfg["model"] = st.sidebar.selectbox("OpenRouter Model", OPENROUTER_MODELS, index=0)
        byok = st.sidebar.text_input("OPENROUTER_API_KEY (optional if set on host)", type="password", key="byok_openrouter")
        cfg["api_key"] = byok.strip() or _get_secret_or_env("OPENROUTER_API_KEY")
        st.sidebar.caption("Key status: " + ("Configured" if cfg["api_key"] else "Enter API key to enable live calls"))
    elif provider == "Local Ollama (127.0.0.1)":
        choices = ollama_models if ollama_models else ["qwen3-vl:4b-instruct"]
        default_idx = choices.index("qwen3-vl:4b-instruct") if "qwen3-vl:4b-instruct" in choices else 0
        cfg["model"] = st.sidebar.selectbox("Local Ollama Model", choices, index=default_idx)

    if provider != "Off (Deterministic Solvers Only)":
        col_t, col_s = st.sidebar.columns(2)
        cfg["temperature"] = col_t.number_input("Temp", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        cfg["seed"] = int(col_s.number_input("Seed", min_value=0, max_value=999999, value=42, step=1))
    return cfg


def _run_live_vlm_on_bytes(
    *,
    task_id: str,
    task_type: str,
    difficulty: int,
    question: str,
    answer_type: str,
    image_bytes: bytes,
    vlm_cfg: dict[str, Any],
    condition: str = "image_question",
) -> tuple[InferenceResult, Any]:
    """Execute a live blinded VLM inference without mutating process-wide env vars."""
    provider = vlm_cfg["provider"]
    if provider == "Off (Deterministic Solvers Only)":
        raise RuntimeError("Select a live VLM provider in the sidebar first.")

    img_sha = sha256_hex(image_bytes)
    with tempfile.TemporaryDirectory() as tmpdir:
        png_path = Path(tmpdir) / f"{task_id}.png"
        png_path.write_bytes(image_bytes)
        blinded = BlindedTask(
            id=task_id,
            task_type=task_type,
            difficulty=difficulty,
            image_path=png_path,
            image_sha256=img_sha,
            question=question,
            answer_type=answer_type,
        )
        t0 = time.perf_counter()
        if provider == "Gemini API":
            if not vlm_cfg["api_key"]:
                raise RuntimeError("Missing GEMINI_API_KEY: paste a key in the sidebar or configure Streamlit Secrets.")
            ev = GeminiEvaluator(
                model=vlm_cfg["model"],
                thinking_level=vlm_cfg["thinking_level"],
                temperature=float(vlm_cfg["temperature"]),
                seed=int(vlm_cfg["seed"]),
                max_retries=1,
                api_key=vlm_cfg["api_key"],
            )
            res = ev.infer(blinded, condition=condition)
        elif provider == "OpenRouter API":
            if not vlm_cfg["api_key"]:
                raise RuntimeError("Missing OPENROUTER_API_KEY: paste a key in the sidebar or configure Streamlit Secrets.")
            res = _infer_openrouter_isolated(
                question=question,
                image_bytes=None if condition == "question_only" else image_bytes,
                model=vlm_cfg["model"],
                temperature=float(vlm_cfg["temperature"]),
                seed=int(vlm_cfg["seed"]),
                api_key=vlm_cfg["api_key"],
            )
        else:
            ev_local = OllamaEvaluator(
                model=vlm_cfg["model"],
                temperature=float(vlm_cfg["temperature"]),
                seed=int(vlm_cfg["seed"]),
                num_ctx=8192,
                max_tokens=512,
                collect_ps_every_call=False,
            )
            res = ev_local.infer(blinded, condition=condition)

        if not res.latency_ms:
            res = InferenceResult(**{**res.__dict__, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)})
        parsed = parse_answer(res.raw_text, answer_type, task_type)
        return res, parsed


def _infer_openrouter_isolated(
    *,
    question: str,
    image_bytes: bytes | None,
    model: str,
    temperature: float,
    seed: int,
    api_key: str,
) -> InferenceResult:
    """Reuse OpenRouter payload builder cleanly with per-call Authorization headers."""
    ev = OpenRouterEvaluator(model=model, temperature=temperature, seed=seed, max_retries=0)
    payload = ev.build_payload(prompt_text=build_prompt_text(question), image_bytes=image_bytes)
    t0 = time.perf_counter()
    try:
        resp = httpx.post(
            OPENROUTER_CHAT_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=60.0,
        )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code >= 400:
            return InferenceResult(raw_text=None, latency_ms=elapsed, attempts=1, http_status=resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message") or {} if choices else {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        usage = data.get("usage") or {}
        return InferenceResult(
            raw_text=str(content) if content is not None else None,
            latency_ms=elapsed,
            attempts=1,
            http_status=resp.status_code,
            model_version=data.get("model"),
            provider=data.get("provider") or "openrouter",
            prompt_tokens=usage.get("prompt_tokens"),
            candidates_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )
    except (httpx.HTTPError, ValueError) as exc:
        return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=1, error=f"{type(exc).__name__}: {exc}")


def _summary_to_dataframe(summary: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for arm, body in summary.items():
        ov = body.get("overall", {})
        ci = ov.get("wilson_ci_95") or [None, None]
        rows.append(
            {
                "Arm / Model": arm,
                "Evaluated": f"{ov.get('evaluated', 0)}/{ov.get('total', 0)}",
                "Correct": ov.get("correct", 0),
                "Accuracy": f"{ov.get('accuracy', 0.0) * 100:.2f}%",
                "Wilson 95% CI": f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]" if ci[0] is not None else "n/a",
                "Parse Failures": ov.get("parse_failures", 0),
                "Mean Latency (ms)": ov.get("mean_latency_ms", 0.0),
            }
        )
    return pd.DataFrame(rows)


def _render_tab_overview(m4_summary: dict[str, Any], m311_summary: dict[str, Any], vlm_cfg: dict[str, Any]) -> None:
    st.subheader("Track 2 Benchmark Overview & Live 3-Case Verification")
    f180 = m4_summary.get("full_180_summary", {})
    q_iq = f180.get("qwen3_vl_4b_instruct_180_iq", {}).get("overall", {})
    q_qo = f180.get("qwen3_vl_4b_instruct_180_qo", {}).get("overall", {})
    m3_ov = f180.get("m311_180", {}).get("overall", {})
    rep = (m4_summary.get("repeatability") or {}).get("qwen3-vl:4b-instruct", {})
    dev_m3 = m311_summary.get("development", {}).get("overall", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("M3.11 (Confirm Held-Out)", f"{m3_ov.get('accuracy', 0.0) * 100:.2f}%", f"+{(m3_ov.get('accuracy', 0.0) - q_iq.get('accuracy', 0.0)) * 100:.2f} pp vs Direct 4B")
    c2.metric("Qwen3-VL-4B Direct vs Blind", f"{q_iq.get('accuracy', 0.0) * 100:.2f}%", f"Blind Q-Only: {q_qo.get('accuracy', 0.0) * 100:.2f}%")
    c3.metric("Direct Repeatability (n=54)", f"{rep.get('raw_agreement', 0.0) * 100:.1f}%", f"{rep.get('flips_correct_to_wrong', 0)} correctness flips")
    c4.metric("Dev Solvability / Mutation", f"{dev_m3.get('strict_e2e_accuracy', 1.0) * 100:.0f}% dev", "6/6 Mutants Killed (1.0)")

    st.markdown(
        "**Pipeline flow:** `difficulty.json` → Procedural Layout (`layout.py`) + Generators (`generators.py`) → "
        "`SceneSpec` Contracts (`spec.py`) → **NetworkX & Alt BFS Dual Solvers** → Vector PNG (`render.py`) → "
        "`BlindedTask` Zero-Leakage Harness (`eval/`) → `M3.11` Separated Doorway ROIs + Integrity Gate"
    )

    if st.button("Run Live 3-Case Verification (`eval.benchmark demo`)", type="primary", key="btn_run_demo"):
        with st.spinner("Verifying SHA-256 hashes and computing live NetworkX answers..."):
            st.session_state["demo_result"] = run_demo(
                dataset_dir=CONFIRM_DIR,
                m4_root=M4_DIR,
                m311_csv=M311_DIR / "confirm_per_task_breakdown.csv",
                task_ids=DEFAULT_CASE_IDS,
                render_figure=False,
            )

    demo_res = st.session_state.get("demo_result")
    if demo_res is None:
        demo_res = run_demo(
            dataset_dir=CONFIRM_DIR,
            m4_root=M4_DIR,
            m311_csv=M311_DIR / "confirm_per_task_breakdown.csv",
            task_ids=DEFAULT_CASE_IDS,
            render_figure=False,
        )
        st.session_state["demo_result"] = demo_res

    cols = st.columns(len(demo_res["cases"]))
    for col, case in zip(cols, demo_res["cases"]):
        with col:
            img_path = ROOT / case["image_path"] if not Path(case["image_path"]).is_absolute() else Path(case["image_path"])
            st.image(str(img_path), caption=f"{case['task_id']} ({case['task_type']}, {case['difficulty']})", width="stretch")
            sha_ok = "SHA-256 Verified" if case["image_sha256_verified"] else "SHA Mismatch"
            nx_ok = "Solver Verified" if case["solver_verified"] else "Mismatch"
            st.success(f"{sha_ok} | {nx_ok} | True NetworkX: **{case['ground_truth']}**")
            st.caption(case["question"])
            p = case["predictions"]
            st.table(
                pd.DataFrame(
                    [
                        {"Arm": "Blind Question-Only (4B)", "Pred": str(p["qwen_qo"])},
                        {"Arm": "Direct Qwen3-VL-4B", "Pred": str(p["qwen_direct"])},
                        {"Arm": "Gemini 2.5 Flash", "Pred": str(p["gemini_2_5_flash"])},
                        {"Arm": "Gemini 3.5 Flash Lite", "Pred": str(p["gemini_3_5_flash_lite"])},
                        {"Arm": "M3.11 Neuro-Symbolic (4B)", "Pred": str(p["m311_decomposed"])},
                    ]
                )
            )
            if vlm_cfg["provider"] != "Off (Deterministic Solvers Only)" and st.button(
                f"Run Live {vlm_cfg['provider']} on {case['task_id']}", key=f"live_case_{case['task_id']}"
            ):
                try:
                    inf, parsed = _run_live_vlm_on_bytes(
                        task_id=case["task_id"],
                        task_type=case["task_type"],
                        difficulty=int(str(case["difficulty"]).lstrip("d")),
                        question=case["question"],
                        answer_type="int",
                        image_bytes=img_path.read_bytes(),
                        vlm_cfg=vlm_cfg,
                    )
                    if inf.error:
                        st.error(inf.error)
                    else:
                        st.info(f"Parsed: **{parsed.parsed}** | Correct: **{str(parsed.parsed) == str(case['ground_truth'])}** ({inf.latency_ms:.0f} ms)")
                except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
                    st.error(str(exc))


def _evaluate_custom_spec(spec: SceneSpec, task_type: str, query: dict[str, Any], question: str) -> dict[str, Any]:
    primary = solve_primary(spec, task_type, query)
    alternative = solve_alternative(spec, task_type, query)
    answer = format_answer(task_type, primary, query)
    ans_type = answer_type_for(task_type, query)
    payload = render_png_bytes(spec)
    sha = sha256_hex(payload)
    validation = validate_task(
        spec=spec,
        task_type=task_type,
        query=query,
        question=question,
        primary=primary,
        alternative=alternative,
        answer=answer,
        answer_type=ans_type,
        image_sha256=sha,
        image_bytes=payload,
    )
    return {
        "spec": spec,
        "task_type": task_type,
        "difficulty": spec.difficulty,
        "query": query,
        "question": question,
        "answer": answer,
        "answer_type": ans_type,
        "primary": primary,
        "alternative": alternative,
        "payload": payload,
        "image_sha256": sha,
        "validation": validation,
    }


def _render_tab_studio(vlm_cfg: dict[str, Any]) -> None:
    st.subheader("Custom Floor-Plan Studio & Dual-Solver Lab")
    st.caption(
        "Generate arbitrary floor plans cleanly from parametric knobs (`build_task`) or mutate doors in `SceneSpec`, "
        "verify independent NetworkX + alternate BFS agreement, inspect M3.11 ROI crops, and test live VLMs."
    )
    base_cfg = load_difficulty_config()

    ctrl_col, out_col = st.columns([1.0, 1.35], gap="large")
    with ctrl_col:
        task_type = st.selectbox("Task Family", TASK_TYPES, index=0, key="studio_task_type")
        c_d, c_s = st.columns(2)
        difficulty = int(c_d.selectbox("Difficulty Tier", (1, 2, 3), index=1, key="studio_diff"))
        seed = int(c_s.number_input("Deterministic Seed", min_value=1, max_value=99999999, value=202612, step=1, key="studio_seed"))

        base_knobs = resolve_knobs(task_type, difficulty, base_cfg)
        use_custom = st.checkbox("Override difficulty knobs cleanly", value=False, key="studio_override")
        custom_knobs = dict(base_knobs)
        if use_custom:
            k1, k2 = st.columns(2)
            custom_knobs["floors"] = int(k1.slider("Floors", 1, 3, int(base_knobs.get("floors", 1)), key="k_floors"))
            custom_knobs["rooms"] = int(k2.slider("Rooms / Floor", 4, 13, int(base_knobs.get("rooms", 6)), key="k_rooms"))
            custom_knobs["extra_doors"] = int(k1.slider("Extra Doors", 0, 5, int(base_knobs.get("extra_doors", 1)), key="k_extra"))
            custom_knobs["blocked_doors"] = int(k2.slider("Blocked Doors (Red X)", 0, 3, int(base_knobs.get("blocked_doors", 1)), key="k_blocked"))
            custom_knobs["one_way"] = int(k1.slider("One-Way Arrow Doors", 0, 3, int(base_knobs.get("one_way", 0)), key="k_oneway"))
            custom_knobs["distractors"] = int(k2.slider("Room Distractors", 0, 6, int(base_knobs.get("distractors", 2)), key="k_dist"))
            custom_knobs["contrast"] = float(k1.slider("Wall Contrast", 0.70, 1.00, float(base_knobs.get("contrast", 1.0)), 0.05, key="k_contrast"))
            custom_knobs["label_noise"] = float(k2.slider("Label Noise", 0.0, 0.6, float(base_knobs.get("label_noise", 0.0)), 0.1, key="k_lnoise"))
        else:
            st.json(base_knobs, expanded=False)

        if st.button("Generate & Verify Custom Floor Plan", type="primary", width="stretch"):
            cfg_override = copy.deepcopy(base_cfg)
            if use_custom:
                cfg_override.setdefault("task_overrides", {}).setdefault(task_type, {})[str(difficulty)] = custom_knobs
            attempts: list[str] = []
            try:
                rec, spec, payload = build_task(
                    task_type=task_type,
                    difficulty=difficulty,
                    seed=seed,
                    scene_id=f"custom-{task_type[:4]}-{seed}",
                    difficulty_config=cfg_override,
                    attempt_log=attempts,
                )
                st.session_state["studio_bundle"] = {
                    "spec": spec,
                    "task_type": rec["task_type"],
                    "difficulty": rec["difficulty"],
                    "query": rec["query"],
                    "question": rec["question"],
                    "answer": rec["answer"],
                    "answer_type": rec["answer_type"],
                    "primary": rec["validation"]["primary_answer"],
                    "alternative": rec["validation"]["alternative_answer"],
                    "payload": payload,
                    "image_sha256": rec["image_sha256"],
                    "validation": rec["validation"],
                    "attempts": attempts,
                }
            except RejectTask as exc:
                st.error(f"Generator rejected infeasible parameters (`RejectTask`): {exc}")
                if attempts:
                    st.code("\n".join(attempts[-10:]))

    bundle = st.session_state.get("studio_bundle")
    if bundle is None:
        rec, spec, payload = build_task(task_type="one_way_doors", difficulty=2, seed=202612, scene_id="custom-onew-202612", difficulty_config=base_cfg)
        bundle = {
            "spec": spec,
            "task_type": rec["task_type"],
            "difficulty": rec["difficulty"],
            "query": rec["query"],
            "question": rec["question"],
            "answer": rec["answer"],
            "answer_type": rec["answer_type"],
            "primary": rec["validation"]["primary_answer"],
            "alternative": rec["validation"]["alternative_answer"],
            "payload": payload,
            "image_sha256": rec["image_sha256"],
            "validation": rec["validation"],
            "attempts": [],
        }
        st.session_state["studio_bundle"] = bundle

    with ctrl_col:
        st.divider()
        st.markdown("**Interactive What-If Door Mutator (`SceneSpec`)**")
        spec_cur: SceneSpec = bundle["spec"]
        editable_doors = [d for d in spec_cur.doors if d.kind == "internal"]
        if editable_doors:
            chosen_id = st.selectbox("Select Interior Door", [d.id for d in editable_doors], key="mut_door_id")
            cur_door = spec_cur.door(chosen_id)
            m1, m2 = st.columns(2)
            new_state = m1.selectbox("Door State", ("open", "blocked"), index=0 if cur_door.state == "open" else 1, key="mut_state")
            new_dir = m2.selectbox("Direction", ("both", "a_to_b", "b_to_a"), index=("both", "a_to_b", "b_to_a").index(cur_door.direction), key="mut_dir")
            if st.button("Apply What-If Mutation & Re-Solve", width="stretch"):
                updated_doors = [
                    Door(
                        id=d.id,
                        floor=d.floor,
                        kind=d.kind,
                        a_room=d.a_room,
                        b_room=d.b_room,
                        exit_label=d.exit_label,
                        state=new_state if d.id == chosen_id else d.state,
                        direction=new_dir if d.id == chosen_id else d.direction,
                        anchor=d.anchor,
                        b_anchor=d.b_anchor,
                    )
                    for d in spec_cur.doors
                ]
                mutated_spec = spec_cur.model_copy(update={"doors": updated_doors})
                try:
                    new_bundle = _evaluate_custom_spec(mutated_spec, bundle["task_type"], bundle["query"], bundle["question"])
                    new_bundle["attempts"] = bundle.get("attempts", [])
                    st.session_state["studio_bundle"] = new_bundle
                    bundle = new_bundle
                except (AnswerFormatError, ValueError) as exc:
                    st.warning(f"Mutation broke `{bundle['task_type']}` contract (`{exc}`): try toggling another door or switching back.")

    with out_col:
        st.image(bundle["payload"], caption=f"{bundle['spec'].scene_id} | SHA-256: {bundle['image_sha256'][:16]}...", width="stretch")
        st.markdown(f"**Question (Blinded Prompt):** {bundle['question']}")
        val = bundle["validation"]
        m_a, m_b, m_c = st.columns(3)
        m_a.metric("NetworkX Primary", str(bundle["primary"]))
        m_b.metric("Alt BFS Cross-Check", str(bundle["alternative"]))
        m_c.metric("Validation Gates", "PASS" if val["passed"] else f"FAIL ({val['gates_failed']})")

        with st.expander("BlindedTask Contract & Validation Checks (Zero Leakage Proof)"):
            st.json({"id": bundle["spec"].scene_id, "task_type": bundle["task_type"], "difficulty": bundle["difficulty"], "image_sha256": bundle["image_sha256"], "question": bundle["question"], "answer_type": bundle["answer_type"]})
            st.dataframe(pd.DataFrame(val["checks"]), width="stretch", hide_index=True)

        with st.expander("Live M3.11 Doorway Channel Extraction (CPU OpenCV / Pillow)"):
            with Image.open(io.BytesIO(bundle["payload"])) as im:
                panels = segment_floor_panels(im.convert("RGB"))
            st.caption(f"Segmented {len(panels)} floor panel(s) cleanly from rendered PNG.")
            if panels:
                _, chs = extract_doorway_channels_from_panel(panels[0].image, floor_index=panels[0].floor_index)
                if chs:
                    ch_idx = st.selectbox("Inspect Doorway Channel", range(len(chs)), format_func=lambda i: f"Panel {chs[i].floor_index} | Pair ({chs[i].c1}, {chs[i].c2}) | {chs[i].geometry_orientation}", key="studio_ch_idx")
                    ch = chs[ch_idx]
                    ca, cb, cc, cd = st.columns(4)
                    ca.image(ch.combined_raw_crop, caption="Raw Crop", width="stretch")
                    cb.image(ch.badge_crop, caption="3x Badge", width="stretch")
                    cc.image(ch.blocked_crop, caption="4x Red-X", width="stretch")
                    cd.image(ch.arrow_crop, caption="3x Arrow", width="stretch")
                    st.json({k: v for k, v in ch.visual_evidence.items() if k != "crop_hashes"})

        if st.button("Test Selected VLM Live on This Custom Floor Plan", key="btn_test_custom_vlm"):
            try:
                inf, parsed = _run_live_vlm_on_bytes(
                    task_id=bundle["spec"].scene_id,
                    task_type=bundle["task_type"],
                    difficulty=bundle["difficulty"],
                    question=bundle["question"],
                    answer_type=bundle["answer_type"],
                    image_bytes=bundle["payload"],
                    vlm_cfg=vlm_cfg,
                )
                if inf.error:
                    st.error(inf.error)
                else:
                    match = str(parsed.parsed) == str(bundle["answer"])
                    (st.success if match else st.warning)(
                        f"Model Parsed: **{parsed.parsed}** | Ground Truth: **{bundle['answer']}** | Exact Match: **{match}** | Latency: `{inf.latency_ms:.0f} ms`"
                    )
                    st.text_area("Raw Model Response", inf.raw_text or "", height=110)
            except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
                st.error(str(exc))


def _render_tab_benchmarks(m4_summary: dict[str, Any]) -> None:
    st.subheader("Held-Out Performance Benchmarks & Deterministic Failure Forensics")
    b1, b2, b3, b4 = st.tabs(["Accuracy & McNemar", "Figures & Knob Curves", "Failure Forensics (157 Errors)", "180-Task Confirm Explorer"])

    with b1:
        st.markdown("#### Paired Stratified Slice (`stratified_18`, n=18)")
        st.dataframe(_summary_to_dataframe(m4_summary.get("paired_18_summary", {})), width="stretch", hide_index=True)
        st.markdown("#### Full Held-Out Dataset (`tasks/confirm_v1/`, n=180)")
        st.dataframe(_summary_to_dataframe(m4_summary.get("full_180_summary", {})), width="stretch", hide_index=True)
        if m4_summary.get("partial_cloud_summary"):
            st.markdown("#### Quota-Capped Cloud Runs (Gemini Free Tier `20 RPD` Cap)")
            st.dataframe(_summary_to_dataframe(m4_summary["partial_cloud_summary"]), width="stretch", hide_index=True)

        st.markdown("#### Paired Exact McNemar Tests")
        mc_rows = [
            {"Comparison": k, "Shared N": v["n_shared"], "Acc A": f"{v['acc_a']*100:.2f}%", "Acc B": f"{v['acc_b']*100:.2f}%", "Delta (pp)": f"{v['delta_pp']:+.2f}", "A-Only / B-Only": f"{v['a_only_correct']} / {v['b_only_correct']}", "Exact p": v["mcnemar"]["p_value_exact"]}
            for k, v in (m4_summary.get("paired_mcnemar_tests") or {}).items()
            if v.get("status") == "ok"
        ]
        st.dataframe(pd.DataFrame(mc_rows), width="stretch", hide_index=True)

    with b2:
        fig_files = (
            ("fig1_model_comparison.png", "Figure 1 — Paired & Full Model Comparison (Wilson 95% CIs)"),
            ("fig2_task_difficulty_heatmap.png", "Figure 2 — 6 Task Types x 3 Difficulties Accuracy Heatmaps"),
            ("fig3_knob_degradation.png", "Figure 3 — Topology & Visual Knob Degradation Curves"),
            ("fig4_failure_diagnosis.png", "Figure 4 — Deterministic Error Taxonomy & Run1/Run2 Repeatability"),
            ("fig5_case_studies.png", "Figure 5 — Side-by-Side Case Studies (Direct VLM vs M3.11 vs NetworkX)"),
        )
        for fname, cap in fig_files:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.image(str(fpath), caption=cap, width="stretch")

        knob_df = load_csv_file(str(ANALYSIS_DIR / "knob_sensitivity.csv"))
        c_arm, c_fac = st.columns(2)
        arm = c_arm.selectbox("Knob Curve Model Arm", sorted(knob_df["arm"].unique()), index=0)
        factor = c_fac.selectbox("Factor / Knob", sorted(knob_df["factor"].unique()), index=0)
        sub = knob_df[(knob_df["arm"] == arm) & (knob_df["factor"] == factor)].copy()
        st.dataframe(sub, width="stretch", hide_index=True)
        if not sub.empty:
            st.bar_chart(sub.set_index("value")["accuracy"])

    with b3:
        diag_df = load_csv_file(str(ANALYSIS_DIR / "failure_diagnosis_cases.csv"))
        f1, f2 = st.columns(2)
        sel_arm = f1.selectbox("Filter Arm", ["ALL"] + sorted(diag_df["arm"].unique()), index=0)
        sel_cat = f2.selectbox("Filter Diagnosis Category", ["ALL"] + sorted(diag_df["diagnosis_category"].unique()), index=0)
        filt = diag_df.copy()
        if sel_arm != "ALL":
            filt = filt[filt["arm"] == sel_arm]
        if sel_cat != "ALL":
            filt = filt[filt["diagnosis_category"] == sel_cat]
        st.caption(f"Showing {len(filt)} diagnosed failure cases.")
        st.dataframe(filt[["arm", "task_id", "task_type", "difficulty", "ground_truth", "predicted", "diagnosis_category", "diagnosis_detail"]], width="stretch", hide_index=True)
        if not filt.empty:
            pick_idx = st.selectbox("Inspect Task PNG & CoT Trace", filt.index.tolist(), format_func=lambda idx: f"{filt.loc[idx, 'arm']} | {filt.loc[idx, 'task_id']} ({filt.loc[idx, 'diagnosis_category']})")
            row = filt.loc[pick_idx]
            ci, ct = st.columns([1.1, 1.0])
            ci.image(str(CONFIRM_DIR / "images" / f"{row['task_id']}.png"), caption=f"{row['task_id']} | GT={row['ground_truth']} vs Pred={row['predicted']}", width="stretch")
            ct.markdown(f"**Diagnosis Detail:** `{row['diagnosis_detail']}`")
            ct.text_area("Raw Model Response Snippet", str(row["raw_response_snippet"]), height=220)

    with b4:
        recs = load_confirm_records()
        m3_df = load_csv_file(str(M311_DIR / "confirm_per_task_breakdown.csv")).set_index("task_id")
        task_ids = [r["id"] for r in recs]
        tid = st.selectbox("Select Confirm Task (n=180)", task_ids, index=0)
        rec = next(r for r in recs if r["id"] == tid)
        c_img, c_info = st.columns([1.1, 1.0])
        c_img.image(str(CONFIRM_DIR / rec["image"]), caption=f"{tid} ({rec['task_type']}, d{rec['difficulty']})", width="stretch")
        c_info.markdown(f"**Question:** {rec['question']}")
        c_info.info(f"**Ground Truth (`{rec['answer_type']}`):** `{rec['answer']}`")
        if tid in m3_df.index:
            m3_row = m3_df.loc[tid]
            c_info.dataframe(pd.DataFrame([{"M3.11 Pred": m3_row["pred"], "Strict Correct": bool(m3_row["strict_correct"]), "Exact Graph": bool(m3_row["exact_graph"]), "Door ID F1": m3_row["door_ids_f1"], "Latency (ms)": m3_row["latency_ms"]}]), width="stretch", hide_index=True)


def _render_tab_m311_xray() -> None:
    st.subheader("Neuro-Symbolic `M3.11` ROI Channel X-Ray & Integrity Gate")
    st.caption(
        "Direct `qwen3-vl:4b-instruct` scores 28.33% on `confirm_v1`; decomposing perception into separated doorway ROIs + "
        "graph structural integrity validation + NetworkX solving raises the same weights to 98.89% (`+70.56 pp`)."
    )

    recs = load_confirm_records()
    src_opts = ["Held-Out `confirm_v1` Task"] + (["Current Studio Custom Floor Plan"] if "studio_bundle" in st.session_state else [])
    src_choice = st.radio("Image Source", src_opts, horizontal=True)
    if src_choice == "Current Studio Custom Floor Plan":
        bundle = st.session_state["studio_bundle"]
        img_bytes, question, task_type, label_txt = bundle["payload"], bundle["question"], bundle["task_type"], bundle["spec"].scene_id
    else:
        tid = st.selectbox("Choose Held-Out Task", [r["id"] for r in recs], index=[r["id"] for r in recs].index("fp-oneway-0121") if any(r["id"] == "fp-oneway-0121" for r in recs) else 0)
        rec = next(r for r in recs if r["id"] == tid)
        img_bytes, question, task_type, label_txt = (CONFIRM_DIR / rec["image"]).read_bytes(), rec["question"], rec["task_type"], tid

    with Image.open(io.BytesIO(img_bytes)) as im:
        panels = segment_floor_panels(im.convert("RGB"))
    st.markdown(f"**Segmented Floor Panels for `{label_txt}` (`{task_type}`):** `{len(panels)}` panel(s)")
    st.caption(f"Question: {question}")
    p_idx = st.selectbox("Select Floor Panel", range(len(panels)), format_func=lambda i: f"Floor {panels[i].floor_index} ({panels[i].box})")
    panel = panels[p_idx]
    roi, channels = extract_doorway_channels_from_panel(panel.image, floor_index=panel.floor_index)

    col_p, col_r = st.columns([1.0, 1.3])
    col_p.image(panel.image, caption=f"Floor {panel.floor_index} Panel | Rooms detected: {len(roi.rooms)} | Doors detected: {len(channels)}", width="stretch")
    with col_r:
        if channels:
            d_idx = st.selectbox("Inspect Separated Doorway Channels", range(len(channels)), format_func=lambda i: f"Pair (c{channels[i].c1}, c{channels[i].c2}) | {channels[i].geometry_orientation}")
            ch = channels[d_idx]
            c1, c2, c3, c4 = st.columns(4)
            c1.image(ch.combined_raw_crop, caption="Raw Doorway", width="stretch")
            c2.image(ch.badge_crop, caption="3x Badge Channel", width="stretch")
            c3.image(ch.blocked_crop, caption="4x Red-X Channel", width="stretch")
            c4.image(ch.arrow_crop, caption="3x Arrow Channel", width="stretch")
            st.json({"orientation": ch.geometry_orientation, "gap_center": ch.gap_center, **{k: v for k, v in ch.visual_evidence.items() if k != "crop_hashes"}})

    st.divider()
    st.markdown("#### Live `L5` Graph Integrity Gate Simulator (`assemble_and_validate_m311_panels`)")
    base_panels: list[dict[str, Any]] = [
        {
            "floor_index": 0,
            "rooms": [{"cid": 0, "room_letter": "A"}, {"cid": 1, "room_letter": "B"}],
            "doors": [{"door_id": "D1", "endpoint_a": "A", "endpoint_b": "B", "blocked_state": "open", "direction_state": "both", "parse_ok": True}],
            "exits": [{"exit_id": "E1", "room_label": "B", "floor_index": 0, "state": "open"}],
            "stairs": [],
        }
    ]
    fault_mode = st.selectbox(
        "Inject Defect Preset",
        (
            "Clean Valid Graph (Expect Solver Executed -> 2)",
            "Corrupt Self-Loop: endpoint_b = A (Expect Refusal)",
            "Uncertain Blocked State (Expect Refusal)",
            "Invalid Blocked Door Target D99 (Expect Refusal)",
            "Duplicate Staircase Terminal on Same Floor (Expect Refusal)",
        ),
    )
    test_panels = copy.deepcopy(base_panels)
    q_sim, t_sim = "What is the minimum number of doors from Room A to Exit E1?", "shortest_route"
    if "Self-Loop" in fault_mode:
        test_panels[0]["doors"][0]["endpoint_b"] = "A"
    elif "Uncertain" in fault_mode:
        test_panels[0]["doors"][0]["blocked_state"] = "uncertain"
    elif "D99" in fault_mode:
        t_sim, q_sim = "blocked_door", "If Door D99 is blocked, can a person in Room A reach Exit E1?"
    elif "Duplicate Staircase" in fault_mode:
        test_panels.append({"floor_index": 1, "rooms": [{"cid": 2, "room_letter": "C"}], "doors": [], "exits": [], "stairs": [{"stair_id": "S1", "cid": 2, "state": "open"}]})
        test_panels[0]["stairs"] = [{"stair_id": "S1", "cid": 0, "state": "open"}, {"stair_id": "S1", "cid": 1, "state": "open"}]

    rep = assemble_and_validate_m311_panels(test_panels)
    disp = dispatch_solver_with_integrity_gate(rep, task_type=t_sim, question=q_sim)
    st.json({"can_solve": rep.can_solve, "structural_valid": rep.structural_valid, "errors": rep.errors, "dispatch_status": disp["status"], "solver_executed": disp["solver_executed"], "answer": disp["answer"]})

    st.divider()
    st.markdown("#### Repeatability Proof (`results/m3_11/repeatability_results.json`, n=14 Hard Tasks)")
    rep_json = load_json_file(str(M311_DIR / "repeatability_results.json"))
    rep_rows = [
        {
            "Sampling Arm": name,
            "Tasks": arm.get("n_tasks"),
            "Answer Repro": arm.get("answer_reproducibility"),
            "Exact Graph Repro": arm.get("exact_graph_reproducibility"),
            "Door State Repro": arm.get("door_state_reproducibility"),
            "Direction Repro": arm.get("oneway_direction_reproducibility"),
            "Crop Diffs": arm.get("total_crop_diffs_across_runs"),
        }
        for name, arm in (rep_json.get("sampling_arms") or {}).items()
    ]
    st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)


def _run_mutation_suite_from_path() -> dict[str, Any]:
    """Load tests/test_eval.py by path so site-packages `tests` cannot shadow it."""
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    spec = importlib.util.spec_from_file_location("vf_test_eval", ROOT / "tests" / "test_eval.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load tests/test_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_mutation_suite()


def _render_tab_validation() -> None:
    st.subheader("Validation Gates, Dataset Integrity & Live Test Suites")
    v1, v2 = st.columns(2)
    with v1:
        st.markdown("#### 1. Frozen Dataset SHA-256 Audit (`verify_dataset`)")
        if st.button("Verify `pilot_v2` & `confirm_v1` Live", type="primary", key="btn_verify_ds"):
            res = {"pilot_v2": verify_dataset(PILOT_DIR), "confirm_v1": verify_dataset(CONFIRM_DIR)}
            st.session_state["ds_verify"] = res
        if "ds_verify" in st.session_state:
            st.json(st.session_state["ds_verify"])

    with v2:
        st.markdown("#### 2. Live 6-Mutant Mutation Suite (`run_mutation_suite`)")
        if st.button("Run 6-Mutant Mutation Suite Live (~10s)", type="primary", key="btn_run_mut"):
            with st.spinner("Injecting 6 defects into solvers, PNGs, prompts, and M3.11 graphs..."):
                st.session_state["mut_report"] = _run_mutation_suite_from_path()
        if "mut_report" in st.session_state:
            mr = st.session_state["mut_report"]
            st.success(f"Killed **{mr['killed']}/{mr['total_mutants']}** mutants (`mutation_score = {mr['mutation_score']}`)")
            st.dataframe(pd.DataFrame(mr["results"]), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 3. Automated Regression Suites (`tests/test_factory.py` & `tests/test_eval.py`)")
    st.info("Latest Verified Full Baseline: **`180 passed in 128.03s`** (`0` failed, `0` skipped) and `ruff check factory eval tests` → **`All checks passed!`**.")
    b1, b2, b3, b4 = st.columns(4)
    cmd_to_run: list[str] | None = None
    if b1.button("Run `ruff check`"):
        cmd_to_run = [sys.executable, "-m", "ruff", "check", "factory", "eval", "tests", "app.py"]
    if b2.button("Run Factory Tests"):
        cmd_to_run = [sys.executable, "-m", "pytest", "-q", "tests/test_factory.py"]
    if b3.button("Run Mutation Pytest"):
        cmd_to_run = [sys.executable, "-m", "pytest", "-q", "tests/test_eval.py", "-k", "mutation"]
    if b4.button("Run Full 180 Tests (~2m)"):
        cmd_to_run = [sys.executable, "-m", "pytest", "-q"]

    if cmd_to_run is not None:
        with st.spinner(f"Executing `{' '.join(cmd_to_run)}`..."):
            try:
                proc = subprocess.run(cmd_to_run, cwd=ROOT, capture_output=True, text=True, timeout=240, check=False)
                st.session_state["last_cli_run"] = {"cmd": " ".join(cmd_to_run), "code": proc.returncode, "out": (proc.stdout or "") + (proc.stderr or "")}
            except subprocess.TimeoutExpired:
                st.error("Subprocess timed out cleanly after 240 seconds.")
    if "last_cli_run" in st.session_state:
        lr = st.session_state["last_cli_run"]
        (st.success if lr["code"] == 0 else st.error)(f"Exit code `{lr['code']}` — `{lr['cmd']}`")
        st.code(lr["out"].strip() or "(no output)")


def main() -> None:
    st.set_page_config(page_title="Visual Task Factory — Track 02", layout="wide")
    st.title("Visual Task Factory — Spatial Graph Benchmark & Audit Dashboard")
    st.caption("Track 02 · Innodata AI Hackathon · Independent NetworkX Formal Ground Truth · Zero-Leakage Blinded Evaluation")

    ollama_ok, ollama_models = probe_local_ollama()
    if ollama_ok:
        st.sidebar.success(f"Local Ollama Live (`127.0.0.1:11434`): {', '.join(ollama_models[:3]) or 'ready'}")
    else:
        st.sidebar.info("Cloud Mode: Local Ollama (`127.0.0.1`) offline — 180-task `M3.11` & `Qwen3-VL` artifacts loaded; all generators, solvers, ROI extractors, mutation checks, and Cloud VLMs run live.")

    vlm_cfg = _resolve_live_vlm_config(ollama_ok, ollama_models)
    with st.sidebar.expander("2-Minute Judge Demo Flow", expanded=False):
        st.markdown(
            "1. **Overview:** Click *Run Live 3-Case Verification* (`5`, `4`, `7`).\n"
            "2. **Studio:** Generate custom knobs or block a door in *What-If Mutator*.\n"
            "3. **M3.11 X-Ray:** Inspect `4x Red-X` / `3x Arrow` crops & trigger `D99` Gate refusal.\n"
            "4. **Benchmarks:** Filter `off_by_one_counting` failures.\n"
            "5. **Validation:** Run the *6-Mutant Mutation Suite*."
        )

    m4_summary = load_json_file(str(ANALYSIS_DIR / "m4_summary.json"))
    m311_summary = load_json_file(str(M311_DIR / "m311_summary.json"))

    tabs = st.tabs(
        [
            "1. Overview & Live Demo",
            "2. Custom Floor-Plan Studio",
            "3. Performance & Failures",
            "4. M3.11 X-Ray & Gate",
            "5. Validation & Test Suites",
        ]
    )
    with tabs[0]:
        _render_tab_overview(m4_summary, m311_summary, vlm_cfg)
    with tabs[1]:
        _render_tab_studio(vlm_cfg)
    with tabs[2]:
        _render_tab_benchmarks(m4_summary)
    with tabs[3]:
        _render_tab_m311_xray()
    with tabs[4]:
        _render_tab_validation()


if __name__ == "__main__":
    main()
