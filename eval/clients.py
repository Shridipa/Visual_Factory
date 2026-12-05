from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .core import SYSTEM_INSTRUCTION, BlindedTask, build_prompt_text

VALID_THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH")
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def make_cache_key(*, task_id: str, image_sha256: str, prompt_hash: str, model: str, provider: str = "gemini", condition: str = "image_question", thinking_level: str | None = None, reasoning_enabled: bool | None = None, reasoning_max_tokens: int | None = None, max_output_tokens: int = 4096, extra_config: str | None = None) -> str:
    lvl = thinking_level.upper() if thinking_level else "NONE"
    rsn = "NONE" if reasoning_enabled is None else str(reasoning_enabled).lower()
    rmax = "NONE" if reasoning_max_tokens is None else str(reasoning_max_tokens)
    img = "NO_IMAGE" if condition == "question_only" else image_sha256
    base = f"{provider}|{condition}|{task_id}|{img}|{prompt_hash}|{model}|{lvl}|{rsn}|{rmax}|{max_output_tokens}"
    return hashlib.sha256((f"{base}|{extra_config}" if extra_config is not None else base).encode("utf-8")).hexdigest()


class PredictionCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("cache_key") and rec.get("inference_error") is None:
                    self._entries[str(rec["cache_key"])] = rec

    def get(self, cache_key: str) -> dict[str, Any] | None:
        return self._entries.get(cache_key)

    def put(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
        if record.get("cache_key") and record.get("inference_error") is None:
            self._entries[str(record["cache_key"])] = record

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(frozen=True)
class InferenceResult:
    raw_text: str | None
    latency_ms: float
    attempts: int
    error: str | None = None
    http_status: int | None = None
    error_body: Any | None = None
    request_id: str | None = None
    attempt_latencies_ms: tuple[float, ...] = ()
    model_version: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    candidates_tokens: int | None = None
    thoughts_tokens: int | None = None
    total_tokens: int | None = None
    has_reasoning: bool | None = None
    response_structure: dict[str, Any] | None = None


def _req_id(headers: Any) -> str | None:
    if not headers or not hasattr(headers, "get"):
        return None
    return next((str(headers.get(k)) for k in ("x-request-id", "x-goog-request-id", "request-id") if headers.get(k)), None)


def _safe_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (json.JSONDecodeError, ValueError):
        return resp.text


def _retry_exceptions() -> tuple[type[BaseException], ...]:
    excs: list[type[BaseException]] = [
        httpx.HTTPError,
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        LookupError,
        TimeoutError,
    ]
    try:
        from google.genai import errors

        excs.append(errors.APIError)
    except ImportError:
        return tuple(excs)
    return tuple(excs)


def _retry_infer(attempts: int, backoff: float, call_fn: Callable[[], InferenceResult], fallback_meta: Callable[[], dict[str, Any]] | None = None) -> InferenceResult:
    latencies: list[float] = []
    meta: dict[str, Any] = {}
    t0 = time.perf_counter()
    retry_excs = _retry_exceptions()
    for idx in range(1, max(1, attempts) + 1):
        a0 = time.perf_counter()
        try:
            res = call_fn()
            latencies.append(round((time.perf_counter() - a0) * 1000.0, 2))
            return InferenceResult(**{**res.__dict__, "attempts": idx, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "attempt_latencies_ms": tuple(latencies)})
        except retry_excs as exc:
            if len(latencies) < idx:
                latencies.append(round((time.perf_counter() - a0) * 1000.0, 2))
            meta = getattr(exc, "_meta", None) or {}
            if not meta and hasattr(exc, "response"):
                resp = getattr(exc, "response", None)
                meta = {"http_status": getattr(exc, "code", None) or getattr(resp, "status_code", None), "error_body": getattr(exc, "details", None) or (getattr(resp, "text", None) if resp else None), "request_id": _req_id(getattr(resp, "headers", None)) if resp else None}
            meta["error"] = f"{type(exc).__name__}: {exc}"
            if idx < max(1, attempts) and backoff > 0:
                time.sleep(backoff * 2 ** (idx - 1))
    extra = fallback_meta() if fallback_meta else {}
    return InferenceResult(raw_text=None, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), attempts=max(1, attempts), attempt_latencies_ms=tuple(latencies), **{**extra, **meta})


class _HttpRetryError(RuntimeError):
    def __init__(self, msg: str, meta: dict[str, Any]) -> None:
        super().__init__(msg)
        self._meta = meta


class GeminiEvaluator:
    def __init__(self, *, model: str = "gemini-3.8-flash", thinking_level: str | None = "MEDIUM", max_output_tokens: int = 4096, temperature: float | None = None, seed: int | None = None, timeout_seconds: float = 60.0, max_retries: int = 3, retry_backoff_seconds: float = 2.0, api_key: str | None = None, client: Any | None = None) -> None:
        lvl = thinking_level.upper() if thinking_level and thinking_level.upper() != "NONE" else None
        if lvl is not None and lvl not in VALID_THINKING_LEVELS:
            raise ValueError(f"Invalid thinking_level {thinking_level!r}; expected one of {VALID_THINKING_LEVELS}")
        self.model, self.thinking_level, self.max_output_tokens = model, lvl, max_output_tokens
        self.temperature, self.seed, self.timeout_seconds = temperature, seed, timeout_seconds
        self.max_retries, self.retry_backoff_seconds = max(1, max_retries), retry_backoff_seconds
        self._api_key, self._client = api_key, client

    def _get_client(self) -> Any:
        if self._client is None:
            key = self._api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("Missing API key: set GEMINI_API_KEY or GOOGLE_API_KEY in the environment.")
            from google import genai
            from google.genai import types
            self._client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)))
        return self._client

    def infer(self, task: BlindedTask, *, condition: str = "image_question") -> InferenceResult:
        img = None if condition == "question_only" else Path(task.image_path).read_bytes()
        prompt = build_prompt_text(task.question)

        def _invoke() -> InferenceResult:
            from google.genai import types
            contents: list[Any] = [prompt] if img is None else [types.Part.from_bytes(data=img, mime_type="image/png"), prompt]
            cfg: dict[str, Any] = {"system_instruction": SYSTEM_INSTRUCTION, "max_output_tokens": self.max_output_tokens}
            if self.thinking_level is not None:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
            if self.temperature is not None:
                cfg["temperature"] = self.temperature
            if self.seed is not None:
                cfg["seed"] = self.seed
            resp = self._get_client().models.generate_content(model=self.model, contents=contents, config=types.GenerateContentConfig(**cfg))
            text = getattr(resp, "text", None)
            if text is None:
                raise ValueError("Gemini returned an empty text payload")
            usage, sdk_http = getattr(resp, "usage_metadata", None), getattr(resp, "sdk_http_response", None)
            return InferenceResult(
                raw_text=str(text), latency_ms=0.0, attempts=1,
                request_id=(_req_id(getattr(sdk_http, "headers", None)) if sdk_http else None) or getattr(resp, "response_id", None),
                model_version=getattr(resp, "model_version", None),
                prompt_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
                candidates_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
                thoughts_tokens=getattr(usage, "thoughts_token_count", None) if usage else None,
                total_tokens=getattr(usage, "total_token_count", None) if usage else None,
            )

        return _retry_infer(self.max_retries, self.retry_backoff_seconds, _invoke)


class OpenRouterEvaluator:
    def __init__(self, *, model: str = DEFAULT_OPENROUTER_MODEL, max_tokens: int = 2048, temperature: float | None = None, seed: int | None = None, reasoning_enabled: bool | None = False, reasoning_max_tokens: int | None = None, provider_allow_fallbacks: bool | None = None, timeout_seconds: float = 60.0, max_retries: int = 0, retry_backoff_seconds: float = 2.0, api_url: str = OPENROUTER_CHAT_URL, http_post: Callable[..., httpx.Response] | None = None) -> None:
        self.model, self.max_tokens, self.temperature, self.seed = model, max_tokens, temperature, seed
        self.reasoning_enabled, self.reasoning_max_tokens = reasoning_enabled, reasoning_max_tokens
        self.provider_allow_fallbacks, self.timeout_seconds = provider_allow_fallbacks, timeout_seconds
        self.total_attempts, self.retry_backoff_seconds = 1 if max_retries <= 0 else max_retries, retry_backoff_seconds
        self.api_url, self._http_post = api_url, http_post

    def build_payload(self, *, prompt_text: str, image_bytes: bytes | None = None) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if image_bytes is not None:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(image_bytes).decode('ascii')}"}})
        payload: dict[str, Any] = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": content}], "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.reasoning_enabled is not None:
            rcfg: dict[str, Any] = {"enabled": self.reasoning_enabled}
            if self.reasoning_enabled and self.reasoning_max_tokens is not None:
                rcfg["max_tokens"] = self.reasoning_max_tokens
            payload["reasoning"] = rcfg
        if self.provider_allow_fallbacks is not None:
            payload["provider"] = {"allow_fallbacks": self.provider_allow_fallbacks}
        return payload

    def infer_text(self, prompt_text: str) -> InferenceResult:
        return self._run(self.build_payload(prompt_text=prompt_text.strip(), image_bytes=None))

    def infer(self, task: BlindedTask, *, condition: str = "image_question") -> InferenceResult:
        img = None if condition == "question_only" else Path(task.image_path).read_bytes()
        return self._run(self.build_payload(prompt_text=build_prompt_text(task.question), image_bytes=img))

    def _run(self, payload: dict[str, Any]) -> InferenceResult:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Missing API key: set OPENROUTER_API_KEY in the environment.")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        def _invoke() -> InferenceResult:
            post = self._http_post or httpx.post
            resp = post(self.api_url, headers=headers, json=payload, timeout=self.timeout_seconds)
            req_id = _req_id(resp.headers)
            if resp.status_code >= 400:
                raise _HttpRetryError(f"HTTPStatusError: {resp.status_code}", {"http_status": resp.status_code, "request_id": req_id, "error_body": _safe_json(resp)})
            data = resp.json()
            choices = data.get("choices") or []
            msg = choices[0].get("message") or {} if choices else {}
            fin = str(choices[0].get("finish_reason")) if choices and choices[0].get("finish_reason") is not None else None
            has_rsn = bool(msg.get("reasoning") or msg.get("reasoning_details"))
            usage = data.get("usage") or {}
            det = usage.get("completion_tokens_details") or {}
            meta = {"http_status": resp.status_code, "request_id": data.get("id") or req_id, "model_version": data.get("model"), "provider": data.get("provider"), "finish_reason": fin, "has_reasoning": has_rsn, "prompt_tokens": usage.get("prompt_tokens"), "candidates_tokens": usage.get("completion_tokens"), "thoughts_tokens": det.get("reasoning_tokens"), "total_tokens": usage.get("total_tokens"), "response_structure": {"top_keys": sorted(data.keys()), "choice_count": len(choices), "message_keys": sorted(msg.keys()) if isinstance(msg, dict) else []}}
            if not choices:
                raise _HttpRetryError("OpenRouter returned no choices", meta)
            content = msg.get("content")
            if isinstance(content, list):
                content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
            if content is None or not str(content).strip():
                err_tag = "truncated_reasoning_only" if fin == "length" and has_rsn else "genuinely_empty_response"
                raise _HttpRetryError(f"{err_tag}: OpenRouter returned empty message content", meta)
            return InferenceResult(raw_text=str(content), latency_ms=0.0, attempts=1, **meta)

        return _retry_infer(self.total_attempts, self.retry_backoff_seconds, _invoke)


def validate_local_ollama_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(f"Refusing non-local Ollama endpoint {base_url!r}; only local endpoints allowed.")
    return base_url.rstrip("/")


def _find_local_digest(base_url: str, model_name: str, http_get: Callable[..., httpx.Response] | None = None) -> str | None:
    try:
        resp = (http_get or httpx.get)(f"{base_url}/api/tags", timeout=10.0)
        if resp.status_code == 200:
            for m in (resp.json() or {}).get("models") or []:
                if model_name in (m.get("name"), m.get("model")) and m.get("digest"):
                    return str(m["digest"])
    except (httpx.HTTPError, ValueError, RuntimeError):
        return None
    return None


class OllamaEvaluator:
    def __init__(self, *, model: str, think: bool | None = None, num_ctx: int = 8192, max_tokens: int = 2048, temperature: float | None = None, seed: int | None = None, top_k: int | None = None, top_p: float | None = None, logprobs: bool | None = None, top_logprobs: int | None = None, timeout_seconds: float = 300.0, max_retries: int = 0, base_url: str = DEFAULT_OLLAMA_BASE_URL, system_prompt: str | None = None, format_json: bool = False, collect_ps_every_call: bool = True, http_post: Callable[..., httpx.Response] | None = None, http_get: Callable[..., httpx.Response] | None = None) -> None:
        self.model, self.think, self.num_ctx, self.max_tokens = model, think, num_ctx, max_tokens
        self.temperature, self.seed, self.top_k, self.top_p = temperature, seed, top_k, top_p
        self.logprobs, self.top_logprobs = logprobs, top_logprobs
        self.timeout_seconds, self.total_attempts = timeout_seconds, 1 if max_retries <= 0 else max_retries
        self.base_url = validate_local_ollama_url(base_url)
        self.system_prompt = SYSTEM_INSTRUCTION if system_prompt is None else system_prompt
        self.format_json, self.collect_ps_every_call = format_json, collect_ps_every_call
        self._http_post, self._http_get = http_post, http_get
        self._client = httpx.Client() if http_post is None or http_get is None else None
        self._show: dict[str, Any] | None = None
        self._version: str | None = None
        self._digest: str | None = None
        self._digest_checked = False
        self._ps: list[dict[str, Any]] | None = None

    def _get(self, url: str, *, timeout: float) -> httpx.Response:
        return (self._http_get or self._client.get)(url, timeout=timeout)  # type: ignore[union-attr]

    def _post_url(self, url: str, *, payload: dict[str, Any], timeout: float) -> httpx.Response:
        return (self._http_post or self._client.post)(url, json=payload, timeout=timeout)  # type: ignore[union-attr]

    def get_version(self) -> str | None:
        if self._version is None:
            try:
                r = self._get(f"{self.base_url}/api/version", timeout=10.0)
                if r.status_code == 200:
                    self._version = str((r.json() or {}).get("version", "")) or None
            except (httpx.HTTPError, ValueError, RuntimeError):
                return None
        return self._version

    def show_model(self) -> dict[str, Any]:
        if self._show is None:
            try:
                r = self._post_url(f"{self.base_url}/api/show", payload={"model": self.model}, timeout=15.0)
                self._show = {"model": self.model, "details": (r.json() or {}).get("details")} if r.status_code == 200 else {"model": self.model}
            except (httpx.HTTPError, ValueError, RuntimeError):
                self._show = {"model": self.model}
        return self._show

    def build_payload(self, *, prompt_text: str, image_bytes: bytes | None = None, images_bytes: list[bytes] | None = None) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "user", "content": prompt_text}
        imgs = images_bytes if images_bytes is not None else ([image_bytes] if image_bytes is not None else None)
        if imgs:
            msg["images"] = [base64.b64encode(raw).decode("ascii") for raw in imgs]
        opts = {k: v for k, v in (("num_ctx", self.num_ctx), ("num_predict", self.max_tokens), ("temperature", self.temperature), ("seed", self.seed), ("top_k", self.top_k), ("top_p", self.top_p)) if v is not None}
        payload: dict[str, Any] = {"model": self.model, "messages": [{"role": "system", "content": self.system_prompt}, msg], "stream": False, "options": opts}
        for k, v in (("format", "json" if self.format_json else None), ("think", self.think), ("logprobs", self.logprobs), ("top_logprobs", self.top_logprobs)):
            if v is not None:
                payload[k] = v
        return payload

    def infer(self, task: BlindedTask, *, condition: str = "image_question") -> InferenceResult:
        img = None if condition == "question_only" else Path(task.image_path).read_bytes()
        return self._execute(self.build_payload(prompt_text=build_prompt_text(task.question), image_bytes=img))

    def infer_prompt(self, *, prompt_text: str, image_path: Path | str | None = None, image_bytes: bytes | None = None, images_bytes: list[bytes] | None = None) -> InferenceResult:
        raw = image_bytes if image_bytes is not None else (Path(image_path).read_bytes() if image_path is not None else None)
        return self._execute(self.build_payload(prompt_text=prompt_text, images_bytes=images_bytes, image_bytes=None if images_bytes is not None else raw))

    def _execute(self, payload: dict[str, Any]) -> InferenceResult:
        show_info, ver = self.show_model(), self.get_version()
        if not self._digest_checked:
            self._digest = _find_local_digest(self.base_url, self.model, self._get)
            self._digest_checked = True
        model_ver = f"{self.model}@{self._digest[:12]}" if self._digest else self.model

        def _invoke() -> InferenceResult:
            resp = self._post_url(f"{self.base_url}/api/chat", payload=payload, timeout=self.timeout_seconds)
            if resp.status_code >= 400:
                raise _HttpRetryError(f"HTTPStatusError: {resp.status_code}", {"http_status": resp.status_code, "error_body": _safe_json(resp)})
            data = resp.json()
            msg = data.get("message") or {}
            think_txt, content = msg.get("thinking"), msg.get("content")
            fin = str(data.get("done_reason")) if data.get("done_reason") is not None else None
            has_rsn = bool(think_txt and str(think_txt).strip())
            pt, et = data.get("prompt_eval_count"), data.get("eval_count")
            tok = (pt or 0) + (et or 0) if pt is not None or et is not None else None
            if self.collect_ps_every_call or self._ps is None:
                try:
                    pr = self._get(f"{self.base_url}/api/ps", timeout=10.0)
                    self._ps = (pr.json() or {}).get("models") or [] if pr.status_code == 200 else []
                except (httpx.HTTPError, ValueError, RuntimeError):
                    self._ps = []
            struct = {"top_keys": sorted(data.keys()), "message_keys": sorted(msg.keys()) if isinstance(msg, dict) else [], "ollama_telemetry": {"ollama_version": ver, "digest": self._digest, "details": show_info.get("details"), "logprobs": data.get("logprobs") if self.logprobs else None, "thinking_chars": len(str(think_txt)) if think_txt else 0, "content_chars": len(str(content)) if content else 0, "ps_snapshot": self._ps}}
            meta = {"http_status": resp.status_code, "request_id": data.get("created_at"), "model_version": model_ver, "provider": "ollama_local", "finish_reason": fin, "prompt_tokens": pt, "candidates_tokens": et, "total_tokens": tok, "has_reasoning": has_rsn, "response_structure": struct}
            if content is None or not str(content).strip():
                tag = "truncated_reasoning_only" if fin == "length" and has_rsn else "genuinely_empty_response"
                raise _HttpRetryError(f"{tag}: Ollama returned empty message.content", {**meta, "request_id": None})
            return InferenceResult(raw_text=str(content), latency_ms=0.0, attempts=1, **meta)

        return _retry_infer(self.total_attempts, 0.0, _invoke, lambda: {"model_version": model_ver, "provider": "ollama_local"})
