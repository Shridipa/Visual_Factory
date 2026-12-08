# Visual Task Factory — Floor-Plan Graph Reasoning Benchmark

**Track 02: Visual Task Factory** — An automated synthetic floor-plan generation, independent formal verification, and multi-model visual evaluation framework built for emergency-egress and spatial graph reasoning.

Every task image, natural-language question, and reference answer is derived deterministically from a validated `SceneSpec`. Reference answers are solved independently via **NetworkX** (`factory/solvers.py`) and an alternate BFS solver (`factory/solvers_alt.py`) — never from rendered pixels or evaluated VLM outputs. Evaluated models receive only `BlindedTask` (`image_path`, `question`, and `SYSTEM_INSTRUCTION`).

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.10+)
python -m pip install -r requirements.txt

# 2. Optional: configure API keys for cloud evaluation
cp .env.example .env

# 3. Run the instant Track-02 demo (verifies PNG SHA-256 hashes + NetworkX solver vs. VLM predictions)
python -m eval.benchmark demo --render-figure

# 4. Run the full automated test suite
python -m pytest -q

# 5. Recompute M4 multi-model tables, knob curves, failure diagnosis CSVs, and benchmark charts
python -m eval.benchmark analyze
```

### Interactive Web App (Local & Streamlit Cloud)

```bash
# Launch interactive 4-tab UI locally (Test VLM, Benchmark Graphs, Cloud Guide, Local LLM Guide)
streamlit run app.py
```

- **Streamlit Community Cloud (`share.streamlit.io`):** Point directly to repository `Shridipa/Visual_Factory`, branch `M2` (or `main`), entrypoint `app.py` (uses `opencv-python-headless` from `requirements.txt`).
- **Docker:** `docker run --rm -p 8501:8501 visual-task-factory streamlit run app.py --server.headless true`

### Docker

```bash
# Build container image
docker build -t visual-task-factory .

# Run default Track-02 demo
docker run --rm visual-task-factory

# Run automated test suite inside container
docker run --rm visual-task-factory python -m pytest -q

# Run dry-run evaluation with optional .env keys
docker run --rm --env-file .env visual-task-factory python -m eval.run_eval --dry-run
```

### Live Evaluation & Neuro-Symbolic Pipeline

```bash
# Local Ollama direct evaluation (requires `ollama serve` + `qwen3-vl:4b-instruct`)
python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_qwen --provider ollama --model qwen3-vl:4b-instruct --temperature 0.0 --seed 42 --one-per-type

# Gemini API evaluation (requires GEMINI_API_KEY)
python -m eval.run_eval --dataset tasks/confirm_v1 --out results/demo_gemini --provider gemini --model gemini-3.5-flash-lite --thinking-level LOW --temperature 0.0 --seed 42 --one-per-type

# M3.11 neuro-symbolic doorway ROI + integrity gate pipeline (Ollama)
python -m eval.m311 --dataset tasks/confirm_v1 --out results/m3_11/confirm_predictions.jsonl
```

---

## Benchmark Highlights (`tasks/confirm_v1/`, Held-Out 180 Tasks)

| Arm / Model | Setting | Subset | Accuracy | Wilson 95% CI |
|---|---|---|---:|---|
| `qwen3-vl:4b-instruct` | `question_only` (blind control) | `180` | **31.67%** (`57/180`) | `[25.3%, 38.8%]` |
| `qwen3-vl:4b-instruct` | Direct VLM (`image_question`) | `180` | **28.33%** (`51/180`) | `[22.3%, 35.3%]` |
| `M3.11` (`qwen3-vl:4b-instruct`) | Separated ROI + Integrity Gate + NetworkX | `180` | **98.89%** (`178/180`) | `[96.0%, 99.7%]` |
| `gemini-2.5-flash` | Direct VLM (`image_question`) | `stratified_18` | **27.78%** (`5/18`, `2` parse fail) | `[12.5%, 50.9%]` |
| `gemini-3.5-flash-lite` | Direct VLM (`thinking_level=LOW`) | `stratified_18` | **61.11%** (`11/18`) | `[38.6%, 79.7%]` |
| `M3.11` (`qwen3-vl:4b-instruct`) | Separated ROI + Integrity Gate + NetworkX | `stratified_18` | **100.00%** (`18/18`) | `[82.4%, 100.0%]` |

Key findings:
- **Holistic Reasoning Gap (`+70.56 pp`, exact McNemar `p = 0.0`):** Direct `qwen3-vl:4b-instruct` scores at blind prior levels (`28.33%` vs. `31.67%`), whereas decomposing perception into separated doorway ROIs + integrity gating + NetworkX solving reaches `98.89%` on `tasks/confirm_v1/` (`180/180 = 100.00%` on `tasks/pilot_v2/`).
- **Off-by-One Exit Door Omission:** `5/7` (`71.4%`) errors on `gemini-3.5-flash-lite` and `7/8` (`87.5%`) errors on quota-capped `gemini-3.5-flash` occur when the model stops inside the exit room instead of counting the exterior `E1` exit door transition.
- **One-Way Direction Collapse:** Both `gemini-2.5-flash` and `gemini-3.5-flash-lite` scored `0%` (`0/3`) on `one_way_doors`, compared with `96.7%` (`29/30`) under `M3.11`.

---

## Repository Structure

```text
factory/                   Parametric floor-plan generator, Pillow renderer, NetworkX & BFS solvers, ML gates
eval/                      6-file blinded VLM harness (__init__, core, clients, run_eval, m311, benchmark)
configs/                   Difficulty profiles and dataset configs (difficulty.json, pilot_v2.json, confirm_v1.json)
tasks/pilot_v2/            180 dev tasks (6 types × 3 difficulties × 10 seeds, SHA-256 verified)
tasks/confirm_v1/          180 frozen held-out confirmation tasks (0 duplicates with pilot_v2)
results/m3_11/             Separated doorway ROI + integrity gate results (180/180 dev, 178/180 confirm)
results/m4_multi_model/    Multi-model evaluation, knob sensitivity CSVs, diagnosed failures, figures (fig1–fig5)
tests/                     Automated regression, geometry, solver, blinded client, M3.11, M4, and demo tests
app.py / .streamlit/       Interactive 4-tab Streamlit UI (VLM tester + custom floor plans, graphs, cloud & local setup guides)
Dockerfile / .dockerignore Containerized Python 3.10 environment and build exclusions
requirements.txt           Minimum tested Python package bounds (Python 3.10+)
.env.example               Environment variable template for optional cloud VLM keys & Ollama URL
AUDIT.md                   Full technical audit, architecture diagrams, CLI reference, and criteria mapping
REPORT.md                  Concise executive Track-02 evaluation report
```

---

## Documentation & Reports

- [AUDIT.md](AUDIT.md) — Complete system architecture, validation gates, M3.11 & M4 benchmark audit, and CLI reference
- [REPORT.md](REPORT.md) — Executive Track-02 project & evaluation report
- [results/m4_multi_model/M4_REPORT.md](results/m4_multi_model/M4_REPORT.md) — Quantitative M4 tables, McNemar tests, repeatability, and knob sensitivity
- [results/m3_11/M3_11_REPORT.md](results/m3_11/M3_11_REPORT.md) — Separated doorway perception & graph integrity engineering report
