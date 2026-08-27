"""
Minimal Ollama HTTP client with structured-output support.

Uses Ollama's native `format=<json schema>` parameter (added in 0.5+) which
constrains the model to emit JSON validating against a pydantic schema.
No LangChain, no Instructor – one small file.
"""
from __future__ import annotations

from typing import Type

import httpx
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434"


class OllamaError(RuntimeError):
    pass


def health(base_url: str = OLLAMA_URL, timeout: float = 5.0) -> bool:
    try:
        with httpx.Client(timeout=timeout) as c:
            return c.get(f"{base_url}/api/tags").status_code == 200
    except httpx.HTTPError:
        return False


def list_models(base_url: str = OLLAMA_URL) -> list[str]:
    with httpx.Client(timeout=10.0) as c:
        r = c.get(f"{base_url}/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]


def chat_structured[T: BaseModel](
    model: str,
    system: str,
    user: str,
    schema: Type[T],
    *,
    temperature: float = 0.2,
    timeout: float = 240.0,
    base_url: str = OLLAMA_URL,
) -> T:
    """Force the model to return JSON validating against `schema`."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "format": schema.model_json_schema(),
        "stream": False,
        "options": {"temperature": temperature},
    }
    with httpx.Client(timeout=timeout) as c:
        r = c.post(f"{base_url}/api/chat", json=payload)
        if r.status_code != 200:
            raise OllamaError(f"Ollama returned {r.status_code}: {r.text[:500]}")
        data = r.json()
    raw = data.get("message", {}).get("content", "")
    if not raw:
        raise OllamaError(f"Empty model response. Full payload: {data}")
    return schema.model_validate_json(raw)
