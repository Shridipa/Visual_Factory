# Local Model Setup & 180-Task Benchmark Guide (`llama.cpp` & `Ollama`)

This guide explains how to host a multimodal Vision-Language Model (VLM) locally using **`llama.cpp` (`llama-server`)** or **`Ollama`** and run the full **180-task Visual Task Factory benchmark** (`tasks/confirm_v1` or `tasks/pilot_v2`) against it without modifying or overwriting any committed baseline results.

---

## 1. Codebase Architecture & Endpoint Compatibility

Before starting a server, note how the current evaluation harness (`eval/`) connects to local models:

- **No UI files in this revision:** This repository contains the CLI harness (`eval/run_eval.py`, `eval/m311.py`, `eval/benchmark.py`) and dataset tooling (`factory/dataset.py`), with no hosted Kaggle/Hugging Face web UI script committed. *(If running an external Kaggle/HF Space UI, note that a remote server cannot reach your laptop's `127.0.0.1` port directly—either run the benchmark CLI locally or use an explicit tunnel if your UI exposes a custom endpoint field.)*
- **Local provider protocol (`eval/clients.py` & `eval/run_eval.py`):**
  - `--provider ollama` uses `OllamaEvaluator`, which speaks **Ollama's native HTTP API** (`/api/chat`, `/api/tags`, `/api/show`, `/api/version`, `/api/ps`) on `http://127.0.0.1:11434` by default (overridable via `--ollama-base-url`).
  - `validate_local_ollama_url()` restricts `--ollama-base-url` strictly to loopback hosts (`127.0.0.1`, `localhost`, `::1`).
  - `OpenRouterEvaluator` speaks OpenAI `/v1/chat/completions`, but hardcodes `https://openrouter.ai/api/v1/chat/completions` and requires `OPENROUTER_API_KEY`—there is **no native `llama.cpp` OpenAI-compatible local provider** in `eval/run_eval.py` yet.
- **Implication for `11434` vs `8080`:**
  - **Ollama** works natively out of the box on port `11434`.
  - **`llama.cpp` (`llama-server`)** exposes an OpenAI-compatible multimodal endpoint at `http://127.0.0.1:8080/v1/chat/completions`, so connecting it to `eval.run_eval` or `eval.m311` requires the lightweight local HTTP bridge in [Step A4](#step-a4-start-the-local-ollama-to-llamacpp-bridge-11434--8080) (`127.0.0.1:11434` -> `127.0.0.1:8080`).
- **Thinking-tag handling (`eval/core.py`):**
  - `parse_answer()` does not strip `<think>...</think>` blocks on its own; instead it takes the last matching integer, `Yes`/`No`, or `D#` token in the response. If a thinking model runs out of tokens mid-thought, an unclosed `<think>` trace can cause `truncated_reasoning_only` errors or stray number matches. The bridge below strips `<think>...</think>` cleanly and routes thoughts to Ollama's `message.thinking` field.

---

## 2. Project Python Environment Setup

In the `Visual_Factory` repository root (Python `3.10+`, `3.13` recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Optional sanity checks (read-only)
python -m factory.dataset --out tasks/confirm_v1 --verify
python -m pytest -q
```

---

## 3. Server Setup: Choose Path A (`llama.cpp`) or Path B (`Ollama`)

### Path A: `llama.cpp` (`llama-server` on Port `8080` — OpenAI-Compatible Vision Endpoint)

#### Step A1. Install build dependencies & compile

```bash
# Fedora / RHEL dependencies (spirv-headers-devel is required for Vulkan shaders)
sudo dnf install -y git cmake gcc gcc-c++ make libcurl-devel vulkan-devel glslc glslang spirv-headers-devel

# Clone and build llama.cpp with Vulkan GPU acceleration
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j$(nproc)
```

> **Build variants:** Omit `-DGGML_VULKAN=ON` for a pure CPU build, or replace it with `-DGGML_CUDA=ON` for NVIDIA CUDA GPUs.

#### Step A2. Download a quantized VLM GGUF + its vision projector (`mmproj`)

```bash
mkdir -p models/qwen3.5-4b
pip install -U "huggingface_hub[cli]"

# Pass --include once per pattern so both model weights and mmproj download cleanly
hf download unsloth/Qwen3.5-4B-GGUF \
  --include "*Q4_K_M.gguf" \
  --include "*mmproj*.gguf" \
  --local-dir ./models/qwen3.5-4b
```

#### Step A3. Start `llama-server` on port `8080`

```bash
./build/bin/llama-server \
  -m ./models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj ./models/qwen3.5-4b/mmproj-F16.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 8192 \
  -ngl 99 \
  --temp 0.0
```

- `--mmproj` is **mandatory** for image inputs.
- `-ngl 99` offloads all model layers to the GPU.
- The server exposes both a web chat UI at `http://127.0.0.1:8080` and an OpenAI-compatible multimodal endpoint at `http://127.0.0.1:8080/v1/chat/completions`.

#### Step A4. Start the local Ollama-to-`llama.cpp` bridge (`11434` -> `8080`)

Save the self-contained bridge script below to `/tmp/ollama_bridge.py` (keeping the repository clean) and run it in a second terminal tab:

```bash
cat <<'EOF' > /tmp/ollama_bridge.py
#!/usr/bin/env python3
"""Local HTTP bridge translating Ollama /api/* calls to llama-server /v1/chat/completions."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

LISTEN_HOST = os.environ.get("OLLAMA_BRIDGE_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("OLLAMA_BRIDGE_PORT", "11434"))
LLAMA_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1/chat/completions")
UPSTREAM_TIMEOUT = float(os.environ.get("OLLAMA_BRIDGE_TIMEOUT", "300"))

_CLOSED_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL)


def _split_thinking(raw_content: str, reasoning_content: str = "") -> tuple[str, str]:
    thinking_parts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        thinking_parts.append(reasoning_content.strip())

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thinking_parts.append(inner)
        return ""

    cleaned = _CLOSED_THINK_RE.sub(_collect, raw_content)
    cleaned = _UNCLOSED_THINK_RE.sub(_collect, cleaned).strip()
    return cleaned, "\n\n".join(thinking_parts)


def _convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    oai_messages: list[dict[str, Any]] = []
    for msg in messages:
        images = msg.get("images") or []
        text = msg.get("content", "")
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": text}]
            for b64 in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
            oai_messages.append({"role": msg["role"], "content": content})
        else:
            oai_messages.append({"role": msg["role"], "content": text})
    return oai_messages


def _extract_logprobs(choice: dict[str, Any]) -> list[dict[str, Any]] | None:
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return None
    content_lp = lp.get("content")
    if not isinstance(content_lp, list):
        return None
    rows: list[dict[str, Any]] = []
    for item in content_lp:
        if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
            rows.append({"token": item.get("token", ""), "logprob": float(item["logprob"])})
    return rows or None


class OllamaToLlamaCppHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/version":
            self._send_json(200, {"version": "0.5.0-bridge"})
        elif self.path in ("/api/tags", "/api/ps"):
            self._send_json(
                200,
                {
                    "models": [
                        {"name": "qwen3-vl:4b", "model": "qwen3-vl:4b"},
                        {"name": "qwen3-vl:4b-instruct", "model": "qwen3-vl:4b-instruct"},
                    ]
                },
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": f"invalid_json: {exc}"})
            return

        if self.path == "/api/show":
            self._send_json(
                200,
                {"modelfile": "", "parameters": "", "details": {"family": "qwen3"}},
            )
            return

        if self.path != "/api/chat":
            self._send_json(404, {"error": "unsupported endpoint"})
            return

        opts = req.get("options") or {}
        is_m311 = req.get("format") == "json" or bool(req.get("logprobs"))
        num_predict = int(opts.get("num_predict", 2048))

        oai_payload: dict[str, Any] = {
            "model": "qwen3.5-4b",
            "messages": _convert_messages(req.get("messages", [])),
            "temperature": opts.get("temperature", 0.0),
            "max_tokens": max(num_predict, 128) if is_m311 else num_predict,
        }
        if opts.get("seed") is not None:
            oai_payload["seed"] = opts["seed"]
        if is_m311:
            # Disable thinking for M3.11 short JSON ROI probes and enforce JSON output.
            oai_payload["chat_template_kwargs"] = {"enable_thinking": False}
            oai_payload["response_format"] = {"type": "json_object"}
        elif req.get("think") is False:
            oai_payload["chat_template_kwargs"] = {"enable_thinking": False}

        if req.get("logprobs"):
            oai_payload["logprobs"] = True
            if req.get("top_logprobs") is not None:
                oai_payload["top_logprobs"] = req["top_logprobs"]

        http_req = urllib.request.Request(
            LLAMA_URL,
            data=json.dumps(oai_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(http_req, timeout=UPSTREAM_TIMEOUT) as resp:
                oai_res = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self._send_json(exc.code, {"error": f"upstream_http_{exc.code}", "detail": err_body})
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send_json(504, {"error": f"upstream_error: {exc}"})
            return

        choice = (oai_res.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        cleaned, thinking_txt = _split_thinking(
            str(msg.get("content") or ""),
            str(msg.get("reasoning_content") or ""),
        )
        usage = oai_res.get("usage") or {}
        out_msg: dict[str, Any] = {"role": "assistant", "content": cleaned}
        if thinking_txt:
            out_msg["thinking"] = thinking_txt

        ollama_resp: dict[str, Any] = {
            "model": req.get("model", "qwen3-vl:4b"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "message": out_msg,
            "done": True,
            "done_reason": choice.get("finish_reason") or "stop",
            "eval_count": usage.get("completion_tokens", 0),
            "prompt_eval_count": usage.get("prompt_tokens", 0),
        }
        lp_rows = _extract_logprobs(choice)
        if lp_rows is not None:
            ollama_resp["logprobs"] = lp_rows

        self._send_json(200, ollama_resp)


if __name__ == "__main__":
    print(f"Bridging Ollama (http://{LISTEN_HOST}:{LISTEN_PORT}) -> llama-server ({LLAMA_URL})...")
    ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), OllamaToLlamaCppHandler).serve_forever()
EOF

python3 /tmp/ollama_bridge.py
```

---

### Path B: `Ollama` (Native Server on Port `11434`)

#### Step B1. Install & start Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve   # listens on http://127.0.0.1:11434 by default
```

#### Step B2. Pull and host a multimodal VLM

```bash
ollama pull qwen3-vl:4b
# Optional: pull the exact non-thinking checkpoint used in the repo's M3.11 / M4 baselines:
# ollama pull qwen3-vl:4b-instruct
```

*(If running Ollama on a non-default local port, pass `--ollama-base-url http://127.0.0.1:<PORT>` to `eval.run_eval`.)*

---

## 4. Running the Benchmark Suite

All commands below should be run from the `Visual_Factory` repository root with `.venv` activated (`source .venv/bin/activate`). Always write to an isolated `--out` folder (e.g., `results/local_custom_run` or `/tmp/...`) so committed baselines in `results/m3_11/` and `results/m4_multi_model/` are never overwritten.

### 4.1 Fast Sanity Checks (Before a Full 180-Task Run)

1. **Dry-run verification (verifies `tasks.jsonl` + PNG SHA-256 hashes without model calls):**
   ```bash
   python -m eval.run_eval \
     --dataset tasks/confirm_v1 \
     --out /tmp/vtf_dry_run \
     --provider ollama \
     --model qwen3-vl:4b \
     --dry-run
   ```

2. **6-task smoke test (1 task per task type: `--one-per-type`):**
   ```bash
   python -m eval.run_eval \
     --dataset tasks/confirm_v1 \
     --out results/local_smoke_6 \
     --provider ollama \
     --model qwen3-vl:4b \
     --ollama-think false \
     --temperature 0.0 \
     --seed 42 \
     --max-output-tokens 2048 \
     --timeout 300 \
     --max-retries 1 \
     --one-per-type
   ```

3. **18-task balanced slice (1 task per `task_type × difficulty` cell: `--stratified-18`):**
   ```bash
   python -m eval.run_eval \
     --dataset tasks/confirm_v1 \
     --out results/local_stratified_18 \
     --provider ollama \
     --model qwen3-vl:4b \
     --ollama-think false \
     --temperature 0.0 \
     --seed 42 \
     --max-output-tokens 2048 \
     --timeout 300 \
     --max-retries 1 \
     --stratified-18
   ```

> **Why `--ollama-think false` matters for `Qwen3.5-4B`:** `Qwen3.5-4B` enables `<think>` reasoning by default. On complex floor-plan diagrams, leaving thinking enabled can exhaust all `2048` output tokens inside `<think>` (`truncated_reasoning_only`), causing `eval.run_eval` to retry 3 times (`~9.5 min` for a single task at `~11 tok/s`). Passing `--ollama-think false` (which the bridge maps to `chat_template_kwargs.enable_thinking = false`) produces clean direct answers in `~46s` per task on laptop GPUs. If you intentionally want to test thinking mode, omit `--ollama-think false` and raise `--max-output-tokens 4096` and `--timeout 600`.

### 4.2 Full 180-Task Benchmark Evaluation (`confirm_v1` & `pilot_v2`)

**Held-out confirmation set (`tasks/confirm_v1`, 180 tasks):**

```bash
python -m eval.run_eval \
  --dataset tasks/confirm_v1 \
  --out results/local_custom_run_confirm \
  --provider ollama \
  --model qwen3-vl:4b \
  --ollama-base-url http://127.0.0.1:11434 \
  --ollama-think false \
  --ollama-num-ctx 8192 \
  --temperature 0.0 \
  --seed 42 \
  --max-output-tokens 2048 \
  --timeout 300 \
  --max-retries 1
```

**Development set (`tasks/pilot_v2`, 180 tasks):**

```bash
python -m eval.run_eval \
  --dataset tasks/pilot_v2 \
  --out results/local_custom_run_pilot \
  --provider ollama \
  --model qwen3-vl:4b \
  --ollama-base-url http://127.0.0.1:11434 \
  --ollama-think false \
  --ollama-num-ctx 8192 \
  --temperature 0.0 \
  --seed 42 \
  --max-output-tokens 2048 \
  --timeout 300 \
  --max-retries 1
```

*(Optional blind baseline control: add `--condition question_only` with a distinct `--out` directory to measure text-only prior accuracy without sending images.)*

### 4.3 M3.11 Neuro-Symbolic ROI Pipeline (Optional)

To run the separated doorway-ROI + NetworkX integrity-gate pipeline against the local server (writing to an isolated file so `results/m3_11/confirm_predictions.jsonl` is untouched):

```bash
python -m eval.m311 \
  --dataset tasks/confirm_v1 \
  --out /tmp/local_m311_confirm/predictions.jsonl
```
*(Add `--max-tasks 1` for a single-task check. Note that `eval.m311` defaults to `http://127.0.0.1:11434` and uses `format_json=True`; the bridge automatically disables thinking and enables JSON mode for `m311` requests.)*

---

## 5. Summary Metrics, Caching & Comparisons

- **Outputs generated per `eval.run_eval` run (`--out <dir>`):**
  - `run_manifest.json` — exact dataset SHA-256, prompt hash, model, and inference parameters.
  - `predictions.jsonl` — append-only cache of every task response, parsed answer, latency, and token usage.
  - `summary.json` — overall accuracy, Wilson 95% CI, coverage, parse/inference error counts, and breakdowns (`by_task_type`, `by_difficulty`, `by_cell`, `by_class`).
- **Resuming & re-scoring without re-running inference:**
  - `PredictionCache` automatically skips tasks already present in `<out>/predictions.jsonl` with `inference_error: null`. If a long 180-task run is interrupted, re-running the exact same command resumes where it left off.
  - To force a fresh run, pass a new `--out` directory or change `--run-tag` (e.g., `--run-tag run2`).
  - To recompute `summary.json` from an existing `predictions.jsonl`, pass `--score-only`.
- **Comparing against committed benchmark baselines:**
  - Print live NetworkX solver verification & recorded multi-model predictions on the 3 case-study tasks (`fp-route-0001`, `fp-oneway-0121`, `fp-multi-0151`):
    ```bash
    python -m eval.benchmark demo
    ```
    *(Omit `--render-figure` unless you intend to regenerate `results/m4_multi_model/figures/fig5_case_studies.png`.)*
  - Recompute all committed M4 tables, McNemar tests, knob sensitivity CSVs, and benchmark figures (`results/m4_multi_model/`):
    ```bash
    python -m eval.benchmark analyze
    ```

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Connection refused` on `11434` | Neither `ollama serve` nor `/tmp/ollama_bridge.py` is running | Start `ollama serve` (Path B) or `llama-server` + `python3 /tmp/ollama_bridge.py` (Path A) |
| `Refusing non-local Ollama endpoint` | Non-loopback host passed to `--ollama-base-url` | Use `127.0.0.1`, `localhost`, or `::1` only |
| `TimeoutError` after `60s` | Default `--timeout` is `60.0`s | Always pass `--timeout 300` for local 4B VLMs on laptop GPUs |
| `truncated_reasoning_only` | Thinking tokens hit `--max-output-tokens` before `</think>` | Pass `--ollama-think false` (recommended) or raise `--max-output-tokens 4096` |
| Image-reading / HTTP 400 error on `llama-server` | Started `llama-server` without `--mmproj` | Restart `llama-server` with `--mmproj ./models/qwen3.5-4b/mmproj-F16.gguf` |
| `ModuleNotFoundError: No module named 'pydantic'` | Running system `python` instead of `.venv` | Run `source .venv/bin/activate` first |

