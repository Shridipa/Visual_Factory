from __future__ import annotations

import base64
import copy
import html
import json
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pandas as pd
import streamlit as st

from eval.clients import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_CHAT_URL,
    GeminiEvaluator,
    InferenceResult,
    OllamaEvaluator,
    OpenRouterEvaluator,
)
from eval.core import (
    SYSTEM_INSTRUCTION,
    BlindedTask,
    build_prompt_text,
    load_blinded_tasks,
    parse_answer,
    wilson_ci,
)
from eval.run_eval import _select_one_per_type, _select_stratified_18
from factory.dataset import build_task, load_tasks, sha256_hex
from factory.difficulty import load_difficulty_config, resolve_knobs
from factory.generators import RejectTask
from factory.solvers import solve as solve_primary
from factory.spec import TASK_TYPES, SceneSpec
from factory.templates import (
    AnswerFormatError,
    answer_type_for,
    format_answer,
    render_question,
)

ROOT = Path(__file__).resolve().parent
CONFIRM_DIR = ROOT / "tasks" / "confirm_v1"
FIGURES_DIR = ROOT / "results" / "m4_multi_model" / "figures"

PROVIDERS = (
    "Auto-Detect from Key",
    "Google Gemini API",
    "OpenRouter API",
    "OpenAI / Custom OpenAI-Compatible API",
    "Local Ollama (http://127.0.0.1:11434)",
    "Local llama.cpp Server (http://127.0.0.1:8080/v1)",
)

MODEL_SUGGESTIONS = {
    "Google Gemini API": "gemini-2.5-flash",
    "OpenRouter API": DEFAULT_OPENROUTER_MODEL,
    "OpenAI / Custom OpenAI-Compatible API": "gpt-4o-mini",
    "Local Ollama (http://127.0.0.1:11434)": "qwen3-vl:4b-instruct",
    "Local llama.cpp Server (http://127.0.0.1:8080/v1)": "local-vlm",
}

GRAPH_CARDS: tuple[tuple[str, str, str], ...] = (
    (
        "fig1_model_comparison.png",
        "1. Overall Model Accuracy vs. Neuro-Symbolic Decomposition",
        "Decomposing vision perception from formal graph solving (M3.11) lifts Qwen3-VL-4B from 28.3% direct accuracy (below its 31.7% image-free guessing baseline) to 98.9% (178/180) on unseen confirm_v1, outperforming both Gemini 2.5 Flash (27.8%) and Gemini 3.5 Lite (61.1%).",
    ),
    (
        "fig2_task_difficulty_heatmap.png",
        "2. Task Family x Difficulty Heatmap",
        "Direct frontier VLMs succeed on simple binary checks such as blocked_door and critical_door (100% for Gemini 3.5 Lite) but collapse to 0% across every difficulty tier of one_way_doors, whereas M3.11 scores 100% in 16 of 18 task-difficulty cells.",
    ),
    (
        "fig3_knob_degradation.png",
        "3. Topology & Visual Knob Sensitivity Curves",
        "As one-way arrows, blocked doors, and room counts increase, direct VLMs degrade sharply toward 0% (yellow/green lines), and direct Qwen drops to 0% on unreachable routes; M3.11 (top dashed blue line) stays steady between 90% and 100% across every difficulty factor.",
    ),
    (
        "fig4_failure_diagnosis.png",
        "4. Error Breakdown & Decoding Repeatability",
        "Over 71% of Gemini 3.5 Lite failures and ~39% of Qwen3-VL-4B failures come from off-by-one counting (stopping inside the final room instead of counting Exit E1), while fixing temperature=0.0 and seed=42 yields 100% exact string and answer repeatability across 54 tasks.",
    ),
    (
        "fig5_case_studies.png",
        "5. Side-by-Side Held-Out Case Studies",
        "Across concrete shortest-route, directional one-way, and multi-floor diagrams (ground truth 5, 4, and 7), every direct VLM miscounts path steps or arrow directions while M3.11 matches the exact formal NetworkX answer on all three.",
    ),
)

_NAV_PAGES = (
    "Test External / Local LLM",
    "Benchmark Graphs & Insights",
    "Cloud API Key Guide",
    "Local LLM Setup Guide",
)


def _inject_saas_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #14110F;
        }

        .stApp {
            background-color: #F9F8F6;
        }

        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 3rem !important;
            max-width: 1180px;
        }

        code, pre, [data-testid="stCodeBlock"] {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Dark Obsidian Left Sidebar matching RecoAI / Standards design */
        [data-testid="stSidebar"] {
            background-color: #14110F !important;
            border-right: 1px solid #26221E;
        }

        [data-testid="stSidebar"] * {
            color: #E7E5E4;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 6px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 10px 14px;
            border-radius: 8px;
            cursor: pointer;
            transition: background-color 0.15s ease;
            border-left: 3px solid transparent;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
            display: none !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background-color: rgba(245, 158, 11, 0.16) !important;
            border-left: 3px solid #F59E0B !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
            color: #FBBF24 !important;
            font-weight: 600 !important;
        }

        .vf-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 4px 18px 4px;
            border-bottom: 1px solid #292524;
            margin-bottom: 16px;
        }

        .vf-brand-badge {
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: #F59E0B;
            color: #14110F;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
        }

        /* Style real Streamlit bordered containers as crisp white SaaS cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E7E5E0 !important;
            border-radius: 12px !important;
            padding: 6px 8px;
            box-shadow: 0 1px 2px rgba(20, 17, 15, 0.04);
        }

        .vf-stat-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 12px 0 16px 0;
        }

        @media (max-width: 900px) {
            .vf-stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }

        .vf-stat-tile {
            background: #FFFFFF;
            border: 1px solid #E7E5E0;
            border-radius: 10px;
            padding: 14px 16px;
        }

        .vf-stat-val {
            font-size: 1.45rem;
            font-weight: 700;
            color: #14110F;
            font-family: 'JetBrains Mono', monospace;
        }

        .vf-stat-lbl {
            font-size: 0.78rem;
            color: #78716C;
            margin-top: 2px;
        }

        .vf-conclusion {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #F59E0B;
            border-radius: 8px;
            padding: 12px 15px;
            margin-top: 10px;
            color: #451A03;
            font-size: 0.93rem;
            line-height: 1.5;
        }

        /* Primary Amber / Gold Button matching reference screenshots */
        button[kind="primary"] {
            background-color: #F59E0B !important;
            color: #14110F !important;
            border: 1px solid #D97706 !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            padding: 0.55rem 1.2rem !important;
        }

        button[kind="primary"]:hover {
            background-color: #EAB308 !important;
            border-color: #B45309 !important;
        }

        /* Prominent API Key field emphasis */
        div[data-testid="stTextInput"] input {
            background-color: #FFFFFF;
            border: 1px solid #D6D3D1;
            border-radius: 8px;
            padding: 12px 14px;
            font-size: 0.96rem;
        }

        [data-testid="stImage"] img {
            border: 1px solid #E7E5E0;
            border-radius: 10px;
            background: #FFFFFF;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_confirm_dataset() -> tuple[list[BlindedTask], dict[str, dict[str, Any]]]:
    blinded = load_blinded_tasks(CONFIRM_DIR)
    gt = {str(r["id"]): r for r in load_tasks(CONFIRM_DIR / "tasks.jsonl")}
    return blinded, gt


def _detect_provider(selected: str, api_key: str) -> str:
    if selected != "Auto-Detect from Key":
        return selected
    k = api_key.strip()
    if k.startswith("AIza"):
        return "Google Gemini API"
    if k.startswith("sk-or-"):
        return "OpenRouter API"
    if k.startswith("sk-"):
        return "OpenAI / Custom OpenAI-Compatible API"
    return "Google Gemini API"


def parse_vlm_json_output(raw_text: str | None, answer_type: str, task_type: str) -> tuple[Any, bool, str | None, str]:
    """UI-layer JSON + fallback parser without modifying core eval code."""
    if not raw_text or not raw_text.strip():
        return None, False, "empty_response", "none"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.DOTALL)
    for candidate in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1] if "{" in cleaned and "}" in cleaned else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                for key in ("answer", "final_answer", "prediction", "result", "value"):
                    if key in obj and obj[key] is not None:
                        val = obj[key]
                        if answer_type == "int":
                            if isinstance(val, int) and not isinstance(val, bool):
                                return val, True, None, "json"
                            m = re.search(r"-?\d+", str(val))
                            if m:
                                return int(m.group()), True, None, "json"
                        else:
                            parsed = parse_answer(str(val), answer_type, task_type)
                            if parsed.parse_ok:
                                return parsed.parsed, True, None, "json"
        except json.JSONDecodeError:
            pass
    fallback = parse_answer(raw_text, answer_type, task_type)
    return fallback.parsed, fallback.parse_ok, fallback.error, "text_fallback"


def _call_openai_style_chat(*, endpoint_url: str, api_key: str, model: str, question: str, image_bytes: bytes) -> InferenceResult:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_prompt_text(question)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    url = endpoint_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    t0 = time.perf_counter()
    try:
        resp = httpx.post(url, headers=headers, json=payload, timeout=60.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code >= 400:
            return InferenceResult(raw_text=None, latency_ms=ms, attempts=1, http_status=resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message") or {} if choices else {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        usage = data.get("usage") or {}
        return InferenceResult(
            raw_text=str(content) if content is not None else None,
            latency_ms=ms,
            attempts=1,
            http_status=resp.status_code,
            model_version=data.get("model") or model,
            prompt_tokens=usage.get("prompt_tokens"),
            candidates_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=1, error=f"{type(exc).__name__}: {exc}")


def _normalize_endpoint_url(endpoint_url: str, default_url: str, *, for_ollama: bool = False) -> str:
    url = (endpoint_url or "").strip() or default_url
    if "://" not in url:
        url = f"http://{url}"
    url = url.rstrip("/")
    if for_ollama:
        for suffix in ("/api/chat", "/api/tags", "/api/generate", "/api", "/v1"):
            if url.lower().endswith(suffix):
                url = url[: -len(suffix)].rstrip("/")
                break
    return url


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _resolve_ollama_base_url(endpoint_url: str) -> str:
    base = _normalize_endpoint_url(endpoint_url, DEFAULT_OLLAMA_BASE_URL, for_ollama=True)
    candidates = [base]
    if base == "http://127.0.0.1:11434":
        candidates.append("http://localhost:11434")
    elif base == "http://localhost:11434":
        candidates.append("http://127.0.0.1:11434")
    for cand in candidates:
        try:
            r = httpx.get(f"{cand}/api/tags", timeout=0.6)
            if r.status_code == 200:
                return cand
        except (httpx.HTTPError, OSError):
            continue
    return base


def _probe_local_endpoint(eff_provider: str, endpoint_url: str) -> tuple[bool, list[str], str]:
    if eff_provider == "Local Ollama (http://127.0.0.1:11434)":
        base = _resolve_ollama_base_url(endpoint_url)
        try:
            r = httpx.get(f"{base}/api/tags", timeout=0.8)
            if r.status_code == 200:
                models = [str(m.get("name") or m.get("model") or "") for m in (r.json() or {}).get("models") or []]
                return True, [m for m in models if m], base
        except (httpx.HTTPError, ValueError, OSError):
            pass
        return False, [], base

    base = _normalize_endpoint_url(endpoint_url, "http://127.0.0.1:8080/v1", for_ollama=False)
    for probe_url in (f"{base}/models", f"{base.rsplit('/v1', 1)[0]}/health"):
        try:
            r = httpx.get(probe_url, timeout=0.8)
            if r.status_code < 400:
                models: list[str] = []
                if probe_url.endswith("/models"):
                    data = r.json() or {}
                    models = [str(m.get("id") or "") for m in data.get("data") or [] if isinstance(m, dict)]
                return True, [m for m in models if m], base
        except (httpx.HTTPError, ValueError, OSError):
            continue
    return False, [], base


def _call_ollama_http(*, base_url: str, model: str, question: str, image_bytes: bytes) -> InferenceResult:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": build_prompt_text(question), "images": [b64]},
        ],
        "stream": False,
        "options": {"num_ctx": 8192, "num_predict": 512, "temperature": 0.0, "seed": 42},
    }
    t0 = time.perf_counter()
    try:
        resp = httpx.post(f"{base_url}/api/chat", json=payload, timeout=120.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code >= 400:
            return InferenceResult(raw_text=None, latency_ms=ms, attempts=1, http_status=resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        msg = data.get("message") or {}
        content = msg.get("content")
        return InferenceResult(
            raw_text=str(content) if content is not None else None,
            latency_ms=ms,
            attempts=1,
            http_status=resp.status_code,
            model_version=data.get("model") or model,
            prompt_tokens=data.get("prompt_eval_count"),
            candidates_tokens=data.get("eval_count"),
        )
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=1, error=f"{type(exc).__name__}: {exc}")


def _run_external_vlm_call(*, provider: str, api_key: str, model: str, endpoint_url: str, task_id: str, task_type: str, difficulty: int, question: str, answer_type: str, image_bytes: bytes) -> InferenceResult:
    if provider in ("Google Gemini API", "OpenRouter API", "OpenAI / Custom OpenAI-Compatible API") and not api_key.strip():
        raise RuntimeError(f"Paste your {provider} key in the API Key field above first.")

    if provider == "OpenRouter API":
        ev = OpenRouterEvaluator(model=model, temperature=0.0, seed=42, max_retries=0)
        payload = ev.build_payload(prompt_text=build_prompt_text(question), image_bytes=image_bytes)
        t0 = time.perf_counter()
        try:
            resp = httpx.post(OPENROUTER_CHAT_URL, headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}, json=payload, timeout=60.0)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code >= 400:
                return InferenceResult(raw_text=None, latency_ms=ms, attempts=1, http_status=resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:250]}")
            data = resp.json()
            choices = data.get("choices") or []
            msg = choices[0].get("message") or {} if choices else {}
            content = msg.get("content")
            if isinstance(content, list):
                content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
            return InferenceResult(raw_text=str(content) if content is not None else None, latency_ms=ms, attempts=1, http_status=resp.status_code, model_version=data.get("model") or model)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=1, error=f"{type(exc).__name__}: {exc}")

    if provider in ("OpenAI / Custom OpenAI-Compatible API", "Local llama.cpp Server (http://127.0.0.1:8080/v1)"):
        norm_url = _normalize_endpoint_url(endpoint_url, "http://127.0.0.1:8080/v1")
        return _call_openai_style_chat(endpoint_url=norm_url, api_key=api_key, model=model, question=question, image_bytes=image_bytes)

    if provider == "Local Ollama (http://127.0.0.1:11434)":
        resolved_ollama = _resolve_ollama_base_url(endpoint_url)
        if not _is_loopback_url(resolved_ollama):
            return _call_ollama_http(base_url=resolved_ollama, model=model, question=question, image_bytes=image_bytes)
        endpoint_url = resolved_ollama

    with tempfile.TemporaryDirectory() as tmpdir:
        png_path = Path(tmpdir) / f"{task_id}.png"
        png_path.write_bytes(image_bytes)
        blinded = BlindedTask(id=task_id, task_type=task_type, difficulty=difficulty, image_path=png_path, image_sha256=sha256_hex(image_bytes), question=question, answer_type=answer_type)
        t0 = time.perf_counter()
        try:
            if provider == "Google Gemini API":
                res = GeminiEvaluator(model=model, thinking_level="LOW", temperature=0.0, seed=42, max_retries=1, api_key=api_key.strip()).infer(blinded)
            else:
                res = OllamaEvaluator(model=model, temperature=0.0, seed=42, num_ctx=8192, max_tokens=512, base_url=endpoint_url or DEFAULT_OLLAMA_BASE_URL, collect_ps_every_call=False).infer(blinded)
        except (ValueError, httpx.HTTPError, OSError) as exc:
            return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=1, error=f"{type(exc).__name__}: {exc}")
        if not res.latency_ms:
            res = InferenceResult(**{**res.__dict__, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)})
        return res


def _markdown_to_plain_english(text: str | None) -> str:
    """Frontend-only formatter converting raw Markdown model output into clean natural English."""
    if not text or not text.strip():
        return ""
    cleaned = re.sub(r"```[a-zA-Z]*\n?", "", text).replace("```", "")
    lines_out: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            if lines_out and lines_out[-1] != "":
                lines_out.append("")
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
        line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
        line = re.sub(r"__([^_]+)__", r"\1", line)
        line = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", line)
        line = line.replace("`", "")
        line = re.sub(r"^\s*[-*+]\s+", "• ", line)
        line = line.replace("->", "to").replace("→", "to")
        lines_out.append(re.sub(r"\s{2,}", " ", line).strip())
    return "\n".join(lines_out).strip()


def _randomize_question_for_spec(rec: dict[str, Any], spec: SceneSpec, prev_q: str) -> tuple[str, Any, str]:
    """Sample a fresh valid question & ground-truth answer over the current SceneSpec."""
    task_type = str(rec["task_type"])
    rng = random.Random()
    ex_lbl = spec.exit_labels[0]
    room_pool = [r for r in spec.rooms if not any(d.kind == "exit" and d.a_room == r.id for d in spec.doors)] or list(spec.rooms)
    if task_type == "multi_floor" and len(spec.floors) > 1:
        top_floor = max(f.index for f in spec.floors)
        upper = [r for r in room_pool if r.floor == top_floor]
        if upper:
            room_pool = upper

    candidates: list[tuple[str, Any, str]] = []
    for _ in range(16):
        sr = rng.choice(room_pool).id
        q: dict[str, Any] = {"start_room": sr}
        if task_type in ("shortest_route", "one_way_doors", "multi_floor"):
            q["exit_label"] = ex_lbl
        elif task_type == "reachable_rooms":
            q["max_transitions"] = rng.randint(1, min(4, max(1, len(spec.rooms) - 1)))
        elif task_type == "blocked_door":
            open_int = [d.id for d in spec.doors if d.kind == "internal" and d.state == "open"]
            if not open_int:
                continue
            q["exit_label"] = ex_lbl
            q["door_id"] = rng.choice(open_int)
        elif task_type == "critical_door":
            q["exit_label"] = ex_lbl
            q["mode"] = "count"
        try:
            prim = solve_primary(spec, task_type, q)
            if task_type in ("shortest_route", "multi_floor") and isinstance(prim, int) and prim < 0:
                continue
            ans = format_answer(task_type, prim, q)
            atype = answer_type_for(task_type, q)
            q_text = render_question(task_type, spec, q, rng)
            candidates.append((q_text, ans, atype))
            if q_text != prev_q:
                return q_text, ans, atype
        except (ValueError, AnswerFormatError, KeyError):
            continue
    if candidates:
        return candidates[0]
    fallback_q = render_question(task_type, spec, dict(rec["query"]), rng)
    return fallback_q, rec["answer"], rec["answer_type"]


def _on_opt2_test_click() -> None:
    o2 = st.session_state.get("opt2_data") or {}
    rec, spec = o2.get("rec"), o2.get("spec")
    if rec is None or spec is None:
        return
    new_q, new_ans, new_atype = _randomize_question_for_spec(rec, spec, st.session_state.get("opt2_question_box", ""))
    st.session_state["opt2_question_box"] = new_q
    st.session_state["opt2_active_answer"] = new_ans
    st.session_state["opt2_active_answer_type"] = new_atype
    st.session_state["opt2_run_pending"] = True


def _summarize_batch_results(provider: str, model: str, rows: list[dict[str, Any]], stopped_reason: str | None) -> dict[str, Any]:
    eval_n = sum(1 for r in rows if r["error"] is None)
    correct_n = sum(1 for r in rows if r["correct"])
    parse_fail_n = sum(1 for r in rows if r["error"] is None and not r["parse_ok"])
    error_n = sum(1 for r in rows if r["error"] is not None)
    lats = [r["latency_ms"] for r in rows if r["error"] is None]
    ci_lo, ci_hi = wilson_ci(correct_n, eval_n) if eval_n else (0.0, 0.0)
    by_tt: dict[str, dict[str, Any]] = {}
    for tt in TASK_TYPES:
        sub = [r for r in rows if r["task_type"] == tt]
        if sub:
            ev = sum(1 for r in sub if r["error"] is None)
            ok = sum(1 for r in sub if r["correct"])
            by_tt[tt] = {"evaluated": ev, "correct": ok, "accuracy": round(ok / ev, 4) if ev else 0.0}
    return {
        "provider": provider,
        "model": model,
        "planned_tasks": len(rows),
        "evaluated": eval_n,
        "correct": correct_n,
        "accuracy": round(correct_n / eval_n, 4) if eval_n else 0.0,
        "wilson_95_ci": [ci_lo, ci_hi],
        "parse_failures": parse_fail_n,
        "errors": error_n,
        "mean_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
        "stopped_early_reason": stopped_reason,
        "by_task_type": by_tt,
        "results": rows,
    }


def _render_tab_test_llm() -> None:
    st.markdown("## External & Local VLM Evaluation")
    st.caption("Paste an API key from any external VLM provider, then evaluate against our 180 held-out tasks or generate your own floor plan.")

    with st.container(border=True):
        api_key = st.text_input(
            "External LLM API Key",
            type="password",
            placeholder="Paste your Google Gemini (AIza...), OpenRouter (sk-or-...), or OpenAI-compatible API key here",
            key="main_api_key",
        )
        c_prov, c_mod, c_url = st.columns([1.2, 1.1, 1.2])
        prov_choice = c_prov.selectbox("Provider", PROVIDERS, index=0, key="main_provider")
        eff_provider = _detect_provider(prov_choice, api_key)
        default_model = MODEL_SUGGESTIONS.get(eff_provider, "gemini-2.5-flash")
        default_url = ""
        if eff_provider == "OpenAI / Custom OpenAI-Compatible API":
            default_url = "https://api.openai.com/v1"
        elif eff_provider == "Local Ollama (http://127.0.0.1:11434)":
            default_url = DEFAULT_OLLAMA_BASE_URL
        elif eff_provider == "Local llama.cpp Server (http://127.0.0.1:8080/v1)":
            default_url = "http://127.0.0.1:8080/v1"

        if st.session_state.get("_last_eff_prov") != eff_provider:
            st.session_state["main_model_input"] = default_model
            st.session_state["main_endpoint_url"] = default_url
            st.session_state["_last_eff_prov"] = eff_provider
        model_id = c_mod.text_input("Model Name", key="main_model_input")
        endpoint_url = c_url.text_input("Endpoint URL (if Custom / Local)", disabled=not default_url, key="main_endpoint_url")

        if eff_provider in ("Local Ollama (http://127.0.0.1:11434)", "Local llama.cpp Server (http://127.0.0.1:8080/v1)"):
            ok_conn, detected_models, resolved_url = _probe_local_endpoint(eff_provider, endpoint_url)
            if ok_conn:
                preview = ", ".join(detected_models[:4]) + (" ..." if len(detected_models) > 4 else "")
                st.success(f"Connected to `{resolved_url}`" + (f" · Available models: `{preview}`" if preview else ""))
                if detected_models and model_id.strip() and model_id.strip() not in detected_models:
                    st.warning(f"Model `{model_id.strip()}` was not found at `{resolved_url}`. Pick one of the available models above (or run `ollama pull {model_id.strip()}`).")
            else:
                hint = "`ollama serve`" if "Ollama" in eff_provider else "`llama-server --host 127.0.0.1 --port 8080 ...`"
                st.warning(f"No connection detected at `{resolved_url}`. Start your local server with {hint} on this machine (or paste a reachable tunnel URL).")

    mode = st.radio(
        "Choose Evaluation Option",
        ("Option 1: Test Against Our Predefined 180 Cases (JSON Parser + Summary)", "Option 2: Create Custom Floor Plan (Seed & Parameters) & Test Model"),
        horizontal=True,
        key="tab1_mode",
    )

    if mode.startswith("Option 1"):
        with st.container(border=True):
            blinded_all, gt_map = _load_confirm_dataset()
            c_scope, c_btn = st.columns([1.6, 1.0], vertical_alignment="bottom")
            scope = c_scope.selectbox(
                "Test Batch Scope",
                ("All 180 Held-Out Cases (confirm_v1)", "18 Stratified Cases (3 per Task Type — Free Tier Friendly)", "6 Quick Cases (1 per Task Type)"),
                index=0,
                key="opt1_scope",
            )
            run_batch = c_btn.button("Run Batch & Summarize JSON", type="primary", width="stretch", key="btn_opt1_run")

            if "180" in scope:
                selected_tasks = blinded_all
            elif "18 Stratified" in scope:
                selected_tasks = _select_stratified_18(blinded_all)
            else:
                selected_tasks = _select_one_per_type(blinded_all)

            st.caption(f"Ready to evaluate `{len(selected_tasks)}` blinded tasks with UI JSON parser (`{eff_provider}` · `{model_id}`). Stops cleanly if rate-limited (`HTTP 429`).")

            if run_batch:
                if eff_provider in ("Google Gemini API", "OpenRouter API", "OpenAI / Custom OpenAI-Compatible API") and not api_key.strip():
                    st.error(f"Paste your {eff_provider} API key above before starting the batch.")
                else:
                    prog = st.progress(0.0, text="Starting blinded evaluation...")
                    rows: list[dict[str, Any]] = []
                    stopped_reason: str | None = None
                    for idx, bt in enumerate(selected_tasks, 1):
                        prog.progress(idx / len(selected_tasks), text=f"Evaluating {idx}/{len(selected_tasks)}: {bt.id} ({bt.task_type})")
                        img_bytes = bt.image_path.read_bytes()
                        res = _run_external_vlm_call(provider=eff_provider, api_key=api_key, model=model_id, endpoint_url=endpoint_url, task_id=bt.id, task_type=bt.task_type, difficulty=bt.difficulty, question=bt.question, answer_type=bt.answer_type, image_bytes=img_bytes)
                        gt_val = gt_map[bt.id]["answer"]
                        if res.error:
                            rows.append({"task_id": bt.id, "task_type": bt.task_type, "difficulty": bt.difficulty, "ground_truth": gt_val, "parsed_answer": None, "parse_ok": False, "parse_mode": "error", "correct": False, "latency_ms": res.latency_ms, "error": res.error, "raw_text": res.raw_text})
                            if res.http_status in (401, 403, 429) or any(tok in res.error for tok in ("ConnectError", "ConnectTimeout", "WinError 10061", "Connection refused", "Refusing non-local")):
                                stopped_reason = res.error
                                break
                        else:
                            p_val, p_ok, p_err, p_mode = parse_vlm_json_output(res.raw_text, bt.answer_type, bt.task_type)
                            is_ok = bool(p_ok and str(p_val).strip().lower() == str(gt_val).strip().lower())
                            rows.append({"task_id": bt.id, "task_type": bt.task_type, "difficulty": bt.difficulty, "ground_truth": gt_val, "parsed_answer": p_val, "parse_ok": p_ok, "parse_mode": p_mode, "correct": is_ok, "latency_ms": res.latency_ms, "error": p_err, "raw_text": res.raw_text})
                    prog.empty()
                    st.session_state["opt1_summary"] = _summarize_batch_results(eff_provider, model_id, rows, stopped_reason)

            summary = st.session_state.get("opt1_summary")
            if summary:
                if summary["stopped_early_reason"]:
                    st.warning(f"Batch stopped early: {summary['stopped_early_reason']}")
                st.markdown(
                    f"""
                    <div class="vf-stat-grid">
                        <div class="vf-stat-tile"><div class="vf-stat-val">{summary['accuracy']*100:.2f}%</div><div class="vf-stat-lbl">Accuracy ({summary['correct']}/{summary['evaluated']})</div></div>
                        <div class="vf-stat-tile"><div class="vf-stat-val">[{summary['wilson_95_ci'][0]*100:.1f}%, {summary['wilson_95_ci'][1]*100:.1f}%]</div><div class="vf-stat-lbl">Wilson 95% CI</div></div>
                        <div class="vf-stat-tile"><div class="vf-stat-val">{summary['parse_failures']} / {summary['errors']}</div><div class="vf-stat-lbl">Parse Fails / Errors</div></div>
                        <div class="vf-stat-tile"><div class="vf-stat-val">{summary['mean_latency_ms']} ms</div><div class="vf-stat-lbl">Mean Latency</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if summary["results"]:
                    st.dataframe(pd.DataFrame(summary["results"])[["task_id", "task_type", "difficulty", "ground_truth", "parsed_answer", "parse_mode", "correct", "latency_ms", "error"]], width="stretch", hide_index=True)
                summary_json_str = json.dumps(summary, indent=2, default=str)
                st.download_button("Download Summarized JSON Report", data=summary_json_str, file_name="vlm_eval_summary.json", mime="application/json")
                with st.expander("View Summarized JSON Output"):
                    st.code(summary_json_str, language="json")

    else:
        base_cfg = load_difficulty_config()
        left_c, right_c = st.columns([0.95, 1.3], gap="large")
        with left_c, st.container(border=True):
            task_type = st.selectbox("Task Type", TASK_TYPES, index=0, key="opt2_tt")
            c_d, c_s = st.columns(2)
            difficulty = int(c_d.selectbox("Difficulty Tier", (1, 2, 3), index=1, key="opt2_diff"))
            seed = int(c_s.number_input("Seed Number", min_value=1, max_value=99999999, value=101, step=1, key="opt2_seed"))

            base_knobs = resolve_knobs(task_type, difficulty, base_cfg)
            with st.expander("Optional Topology & Visual Knobs"):
                override = st.checkbox("Use custom parameters", value=False, key="opt2_override")
                knobs = dict(base_knobs)
                if override:
                    k1, k2 = st.columns(2)
                    if task_type == "multi_floor":
                        knobs["floors"] = int(k1.slider("Floors", 2, 3, max(2, int(base_knobs.get("floors", 2))), key="o2_fl"))
                    else:
                        knobs["floors"] = 1
                        k1.caption("Floors: 1 (use multi_floor for 2-3)")
                    knobs["rooms"] = int(k2.slider("Rooms / Floor", 4, 13, int(base_knobs.get("rooms", 6)), key="o2_rm"))
                    knobs["blocked_doors"] = int(k1.slider("Blocked Doors", 0, 3, int(base_knobs.get("blocked_doors", 1)), key="o2_blk"))
                    knobs["one_way"] = int(k2.slider("One-Way Arrows", 0, 3, int(base_knobs.get("one_way", 0)), key="o2_ow"))
                    knobs["distractors"] = int(k1.slider("Distractors", 0, 6, int(base_knobs.get("distractors", 2)), key="o2_dis"))
                    knobs["contrast"] = float(k2.slider("Contrast", 0.70, 1.00, float(base_knobs.get("contrast", 1.0)), 0.05, key="o2_con"))

        cfg_run = copy.deepcopy(base_cfg)
        if st.session_state.get("opt2_override"):
            cfg_run.setdefault("task_overrides", {}).setdefault(task_type, {})[str(difficulty)] = knobs

        cache_sig = (task_type, difficulty, seed, json.dumps(cfg_run["task_overrides"].get(task_type, {}).get(str(difficulty), {}), sort_keys=True))
        if st.session_state.get("opt2_sig") != cache_sig:
            try:
                rec, spec, payload = build_task(task_type=task_type, difficulty=difficulty, seed=seed, scene_id=f"custom-{task_type[:4]}-{seed}", difficulty_config=cfg_run)
                st.session_state["opt2_data"] = {"rec": rec, "spec": spec, "payload": payload, "error": None}
                st.session_state["opt2_sig"] = cache_sig
                st.session_state["opt2_question_box"] = rec["question"]
                st.session_state["opt2_active_answer"] = rec["answer"]
                st.session_state["opt2_active_answer_type"] = rec["answer_type"]
            except RejectTask as exc:
                st.session_state["opt2_data"] = {"rec": None, "spec": None, "payload": None, "error": str(exc)}
                st.session_state["opt2_sig"] = cache_sig

        o2 = st.session_state["opt2_data"]
        with right_c, st.container(border=True):
            if o2["error"]:
                st.error(f"Generator rejected incompatible knob combination: {o2['error']}")
            else:
                rec = o2["rec"]
                active_ans = st.session_state.get("opt2_active_answer", rec["answer"])
                active_atype = st.session_state.get("opt2_active_answer_type", rec["answer_type"])
                st.image(o2["payload"], caption=f"{rec['id']} · {rec['task_type']} (d{rec['difficulty']}, seed={rec['seed']}) · True NetworkX Answer: {active_ans}", width="stretch")
                st.session_state.setdefault("opt2_question_box", rec["question"])
                active_q = st.text_area("Question sent to model", height=95, key="opt2_question_box")

                if "opt2_out_box" not in st.session_state:
                    st.session_state["opt2_out_box"] = "Click 'Test Model on This Floor Plan' above to inspect the model response here."
                st.button("Test Model on This Floor Plan", type="primary", width="stretch", key="btn_opt2_test", on_click=_on_opt2_test_click)

                if st.session_state.pop("opt2_run_pending", False):
                    try:
                        res = _run_external_vlm_call(provider=eff_provider, api_key=api_key, model=model_id, endpoint_url=endpoint_url, task_id=rec["id"], task_type=rec["task_type"], difficulty=rec["difficulty"], question=active_q, answer_type=active_atype, image_bytes=o2["payload"])
                        if res.error:
                            st.session_state["opt2_out_box"] = f"Provider Error: {res.error}\nLatency: {res.latency_ms} ms"
                        else:
                            p_val, p_ok, p_err, p_mode = parse_vlm_json_output(res.raw_text, active_atype, rec["task_type"])
                            match = bool(p_ok and str(p_val).strip().lower() == str(active_ans).strip().lower())
                            formatted_english = _markdown_to_plain_english(res.raw_text)
                            st.session_state["opt2_out_box"] = (
                                f"Provider / Model : {eff_provider} ({model_id})\n"
                                f"Parsed Answer    : {p_val} (mode={p_mode}, ok={p_ok}, err={p_err})\n"
                                f"NetworkX Truth   : {active_ans}\n"
                                f"Exact Match      : {match}\n"
                                f"Latency          : {res.latency_ms} ms\n\n"
                                f"Model Explanation:\n{formatted_english}"
                            )
                    except (RuntimeError, ValueError, OSError, httpx.HTTPError) as exc:
                        st.session_state["opt2_out_box"] = f"Setup Error: {exc}"

                st.text_area("Model Test Output", height=210, key="opt2_out_box")


def _render_tab_graphs() -> None:
    st.markdown("## Benchmark Graphs & Key Findings")
    st.caption("All visual benchmark evidence generated on the frozen 180-task held-out dataset (confirm_v1).")
    for fname, title, conclusion in GRAPH_CARDS:
        fpath = FIGURES_DIR / fname
        with st.container(border=True):
            st.markdown(f"#### {title}")
            if fpath.exists():
                st.image(str(fpath), width="stretch")
            st.markdown(f'<div class="vf-conclusion"><strong>Conclusion:</strong> {html.escape(conclusion)}</div>', unsafe_allow_html=True)


def _render_tab_cloud_guide() -> None:
    st.markdown("## Cloud LLM API Key Guide")
    st.caption("Visual Task Factory works with any cloud multimodal API via the Tab 1 evaluator or CLI.")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown("#### Option A: Google Gemini API (Free Tier Available)")
        st.markdown(
            "1. Open **Google AI Studio**: `https://aistudio.google.com/apikey`\n"
            "2. Sign in with a Google account and click **Create API Key**.\n"
            "3. Copy the key (`AIza...`) and paste it into the **External LLM API Key** box on Tab 1.\n"
            "4. Choose **`gemini-2.5-flash`** or **`gemini-3.5-flash-lite`**.\n\n"
            "*Note: Google's Free Tier caps daily usage at ~20 requests/day per model (`HTTP 429`), so use the 18-task Stratified slice or Option 2 on Tab 1 with a free key.*"
        )
    with c2, st.container(border=True):
        st.markdown("#### Option B: OpenRouter API (Multi-Model & `:free` VLMs)")
        st.markdown(
            "1. Open **OpenRouter Keys**: `https://openrouter.ai/keys`\n"
            "2. Click **Create Key** (`sk-or-...`) and paste it into Tab 1.\n"
            "3. Select a multimodal model such as `nvidia/nemotron-3.5-super-vl:free` or `google/gemini-2.5-flash`.\n"
            "4. Any OpenAI-compatible provider (OpenAI, Together, Groq) also works by picking **OpenAI / Custom API** and entering its `/v1` base URL."
        )

    with st.container(border=True):
        st.markdown("#### Optional CLI Batch Evaluation")
        st.code(
            "# Store key cleanly in .env (see .env.example)\n"
            "export GEMINI_API_KEY=\"AIza...\"   # PowerShell: $env:GEMINI_API_KEY=\"AIza...\"\n\n"
            "# Run blinded evaluation on confirm_v1\n"
            "python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_gemini \\\n"
            "    --provider gemini --model gemini-2.5-flash --temperature 0.0 --seed 42 --one-per-type",
            language="bash",
        )


def _render_tab_local_guide() -> None:
    st.markdown("## Local LLM Setup Guide (Ollama & `llama.cpp`)")
    st.caption("Run open-weight VLMs 100% locally with zero API costs and full deterministic reproducibility.")

    st.markdown(
        '<div class="vf-conclusion"><strong>Local vs. Cloud Note:</strong> Local servers bind to <code>127.0.0.1</code> on your own computer. To test them inside Tab 1, run <code>streamlit run app.py</code> locally on the same machine as Ollama or <code>llama-server</code>.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown("#### 1. Ollama Server (`OllamaEvaluator` & `M3.11`)")
        st.markdown(
            "1. Install Ollama from `https://ollama.com`.\n"
            "2. Pull the benchmarked 4B multimodal model and start the local server (`http://127.0.0.1:11434`):\n"
        )
        st.code("ollama pull qwen3-vl:4b-instruct\nollama serve", language="bash")
        st.markdown("3. In **Tab 1** (running locally), select **`Local Ollama (http://127.0.0.1:11434)`**, leave the API key blank, and test on 180 cases or a custom seed—or run the full CLI / `M3.11` neuro-symbolic pipeline:")
        st.code(
            "# Direct local evaluation\n"
            "python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_qwen \\\n"
            "    --provider ollama --model qwen3-vl:4b-instruct --temperature 0.0 --seed 42\n\n"
            "# Full M3.11 ROI crop + integrity gate pipeline (98.89%)\n"
            "python -m eval.m311 --dataset tasks/confirm_v1 --out results/m3_11/confirm_predictions.jsonl",
            language="bash",
        )

    with c2, st.container(border=True):
        st.markdown("#### 2. `llama.cpp` Multimodal Server (`llama-server`)")
        st.markdown(
            "1. Download or build `llama.cpp` (`llama-server`) plus a GGUF VLM checkpoint and its multimodal projector (`mmproj-*.gguf`).\n"
            "2. Launch `llama-server` on port `8080` exposing an OpenAI-compatible `/v1/chat/completions` vision endpoint:"
        )
        st.code(
            "llama-server \\\n"
            "  -m Qwen3-VL-4B-Instruct-Q4_K_M.gguf \\\n"
            "  --mmproj mmproj-Qwen3-VL-4B-f16.gguf \\\n"
            "  --host 127.0.0.1 --port 8080 --ctx-size 8192",
            language="bash",
        )
        st.markdown(
            "3. In **Tab 1** (when running `streamlit run app.py` locally), select **`Local llama.cpp Server (http://127.0.0.1:8080/v1)`**, leave the API key blank, and test any held-out or custom-seed floor plan live."
        )


def main() -> None:
    st.set_page_config(page_title="Visual Task Factory", layout="wide")
    _inject_saas_theme()

    with st.sidebar:
        st.markdown(
            """
            <div class="vf-sidebar-brand">
                <span class="vf-brand-badge">VF</span>
                <div>
                    <div style="font-weight:700;font-size:1.0rem;color:#FAFAF9;line-height:1.15;">Visual Factory</div>
                    <div style="font-size:0.74rem;color:#A8A29E;">Track 02 Benchmark</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        active_page = st.radio("Navigation", _NAV_PAGES, label_visibility="collapsed", key="nav_page")

    if active_page == _NAV_PAGES[0]:
        _render_tab_test_llm()
    elif active_page == _NAV_PAGES[1]:
        _render_tab_graphs()
    elif active_page == _NAV_PAGES[2]:
        _render_tab_cloud_guide()
    else:
        _render_tab_local_guide()


if __name__ == "__main__":
    main()
