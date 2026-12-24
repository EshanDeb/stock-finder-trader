"""LiteLLM wrapper for provider-agnostic LLM calls (Gemini by default)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from .data import ROOT_DIR

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = (
    "gemini/gemini-3.5-flash",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-lite",
)

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_EXC_NAMES = {
    "ServiceUnavailableError",
    "RateLimitError",
    "Timeout",
    "APIConnectionError",
    "InternalServerError",
    "BadGatewayError",
    "GatewayTimeoutError",
    "NotFoundError",
}
_RETRYABLE_MARKERS = (
    "503",
    "429",
    "unavailable",
    "high demand",
    "overloaded",
    "rate limit",
    "resource_exhausted",
    "temporarily",
    "timed out",
    "timeout",
)

LLM_NOT_CONFIGURED = (
    "LLM is not configured. Copy .env.example to .env and set GEMINI_API_KEY "
    "(and install litellm from requirements-agent.txt) to enable it."
)


def _read_project_env(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from the project's .env file only."""
    p = env_path or (ROOT_DIR / ".env")
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def normalize_model(model: str | None) -> str:
    """Normalize shorthand prefixes (e.g. 'google:gemini-...' -> 'gemini/gemini-...')."""
    raw = (model or "").strip() or DEFAULT_MODEL
    if raw.startswith("google:"):
        return "gemini/" + raw[len("google:"):]
    if raw.startswith("google/"):
        return "gemini/" + raw[len("google/"):]
    if ":" in raw and "/" not in raw:
        provider, name = raw.split(":", 1)
        if provider and name:
            return f"{provider}/{name}"
    return raw


def get_llm_model(env_path: Path | None = None) -> str:
    vals = _read_project_env(env_path)
    return normalize_model(vals.get("LLM_MODEL") or DEFAULT_MODEL)


def get_fallback_models(env_path: Path | None = None, primary: str | None = None) -> list[str]:
    """Return normalized backup model list from LLM_FALLBACK_MODELS or sensible defaults."""
    vals = _read_project_env(env_path)
    if "LLM_FALLBACK_MODELS" in vals:
        raw = vals["LLM_FALLBACK_MODELS"].strip()
        if not raw:
            return []
        candidates = [normalize_model(part) for part in raw.split(",") if part.strip()]
    else:
        candidates = list(DEFAULT_FALLBACK_MODELS)

    prim = normalize_model(primary or get_llm_model(env_path))
    out: list[str] = []
    for m in candidates:
        if m != prim and m not in out:
            out.append(m)
    return out


def _is_retryable_error(exc: Exception) -> bool:
    if exc.__class__.__name__ == "AuthenticationError":
        return False
    status = getattr(exc, "status_code", None)
    if status in _RETRYABLE_STATUS_CODES:
        return True
    if exc.__class__.__name__ in _RETRYABLE_EXC_NAMES:
        return True
    msg = str(exc).lower()
    if "invalid api key" in msg or "api_key_invalid" in msg:
        return False
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


def _get_api_key(model: str, env_path: Path | None = None) -> Optional[str]:
    vals = _read_project_env(env_path)
    generic = vals.get("LLM_API_KEY", "").strip()
    if model.startswith("gemini/") or model.startswith("google/"):
        return vals.get("GEMINI_API_KEY", "").strip() or vals.get("GOOGLE_API_KEY", "").strip() or generic or None
    if model.startswith("anthropic/"):
        return vals.get("ANTHROPIC_API_KEY", "").strip() or generic or None
    if model.startswith("openai/"):
        return vals.get("OPENAI_API_KEY", "").strip() or generic or None
    return generic or vals.get("GEMINI_API_KEY", "").strip() or vals.get("ANTHROPIC_API_KEY", "").strip() or vals.get("OPENAI_API_KEY", "").strip() or None


def _get_api_base(env_path: Path | None = None) -> Optional[str]:
    vals = _read_project_env(env_path)
    base = vals.get("LLM_API_BASE", "").strip()
    return base or None


def is_llm_configured(env_path: Path | None = None) -> bool:
    """True when litellm is installed and a matching API key is set in project .env."""
    model = get_llm_model(env_path)
    if not _get_api_key(model, env_path):
        return False
    return importlib.util.find_spec("litellm") is not None


def _extract_json_text(text: str) -> str:
    """Extract raw JSON object from a model response (handles markdown code fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _call_model(
    litellm_mod: Any,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    temperature: float | None,
    max_tokens: int,
    api_base: Optional[str],
) -> tuple[T, str]:
    schema_hint = json.dumps(response_model.model_json_schema(), separators=(",", ":"))
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": f"{system_prompt}\n\nRespond ONLY with a valid JSON object matching this JSON Schema:\n{schema_hint}",
            },
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "api_key": api_key,
        "drop_params": True,
        "response_format": {"type": "json_object"},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if api_base:
        kwargs["api_base"] = api_base

    try:
        resp = litellm_mod.completion(**kwargs)
    except Exception as exc:
        # Retry once without response_format only if provider rejected JSON mode
        if "response_format" in str(exc).lower() or "json_object" in str(exc).lower():
            kwargs.pop("response_format", None)
            resp = litellm_mod.completion(**kwargs)
        else:
            raise

    content = ""
    if resp and getattr(resp, "choices", None):
        msg = resp.choices[0].message
        content = getattr(msg, "content", "") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)

    raw_json = _extract_json_text(str(content))
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON: {exc}. Raw snippet: {raw_json[:300]}") from exc

    parsed = response_model.model_validate(data)
    return parsed, model


def structured_completion(
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T],
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 2500,
    env_path: Path | None = None,
) -> tuple[T, str]:
    """Call LiteLLM with automatic backup model fallback on transient errors (503/429/timeout)."""
    primary = normalize_model(model or get_llm_model(env_path))
    primary_key = _get_api_key(primary, env_path)
    if not primary_key:
        raise RuntimeError(LLM_NOT_CONFIGURED)

    try:
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm
    except ImportError as exc:
        raise RuntimeError(LLM_NOT_CONFIGURED) from exc

    api_base = _get_api_base(env_path)
    candidates: list[tuple[str, str]] = [(primary, primary_key)]
    for fb in get_fallback_models(env_path=env_path, primary=primary):
        fb_key = _get_api_key(fb, env_path)
        if fb_key:
            candidates.append((fb, fb_key))

    last_exc: Optional[Exception] = None
    for idx, (cand_model, cand_key) in enumerate(candidates):
        try:
            return _call_model(
                litellm_mod=litellm,
                model=cand_model,
                api_key=cand_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_base=api_base,
            )
        except Exception as exc:
            last_exc = exc
            has_next = idx + 1 < len(candidates)
            if has_next and _is_retryable_error(exc):
                continue
            raise

    assert last_exc is not None
    raise last_exc
