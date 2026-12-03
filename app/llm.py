"""Thin LLM adapter for vision transcription and tutor chat.

Provider and model are configured via environment variables:
- LLM_PROVIDER: gemini | openai | anthropic | mock
- LLM_MODEL: e.g. gemini-2.5-flash, gpt-4o-mini, claude-3-5-sonnet-latest
- LLM_API_KEY: API key (never committed; loaded from .env)
- LLM_BASE_URL: optional override for OpenAI-compatible endpoints
"""

from __future__ import annotations

import base64
import json
import os
from typing import Optional

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    """Friendly, user-facing error for LLM/network/config failures."""


def _get_config() -> tuple[str, str, str, str]:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    return provider, model, api_key, base_url


def has_real_api_key() -> bool:
    provider, _, api_key, _ = _get_config()
    return provider != "mock" and bool(api_key) and api_key != "your_api_key_here"


def _require_key(provider: str, api_key: str) -> None:
    if not api_key or api_key == "your_api_key_here":
        raise LLMError(
            f"LLM_API_KEY is not set for provider '{provider}'. "
            "Add your key in .env (or set LLM_PROVIDER=mock for offline testing)."
        )


async def call_llm(
    system_prompt: str,
    user_prompt: str,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    json_mode: bool = False,
) -> str:
    """Send a text or vision+text prompt to the configured LLM provider."""
    provider, model, api_key, base_url = _get_config()

    if provider == "mock":
        return _mock_response(system_prompt, user_prompt, has_image=image_bytes is not None)

    _require_key(provider, api_key)

    async with httpx.AsyncClient(timeout=45.0) as client:
        if provider == "gemini":
            return await _call_gemini(
                client, model, api_key, system_prompt, user_prompt, image_bytes, image_mime, json_mode
            )
        if provider == "openai":
            return await _call_openai(
                client, model, api_key, base_url, system_prompt, user_prompt, image_bytes, image_mime, json_mode
            )
        if provider == "anthropic":
            return await _call_anthropic(
                client, model, api_key, system_prompt, user_prompt, image_bytes, image_mime
            )
        raise LLMError(f"Unsupported LLM_PROVIDER: {provider}")


async def _call_gemini(
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    image_bytes: Optional[bytes],
    image_mime: str,
    json_mode: bool,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts = [{"text": user_prompt}]
    if image_bytes is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": image_mime,
                    "data": base64.b64encode(image_bytes).decode("utf-8"),
                }
            }
        )
    payload: dict = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.3},
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    resp = await client.post(url, json=payload)
    if resp.status_code >= 400:
        raise LLMError(f"Gemini API error ({resp.status_code}): {resp.text[:250]}")
    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Unexpected Gemini response format: {exc}") from exc


async def _call_openai(
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
    image_bytes: Optional[bytes],
    image_mime: str,
    json_mode: bool,
) -> str:
    endpoint = (base_url.rstrip("/") if base_url else "https://api.openai.com/v1") + "/chat/completions"
    user_content: list | str
    if image_bytes is not None:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
        ]
    else:
        user_content = user_prompt

    payload: dict = {
        "model": model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = await client.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
    )
    if resp.status_code >= 400:
        raise LLMError(f"OpenAI API error ({resp.status_code}): {resp.text[:250]}")
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Unexpected OpenAI response format: {exc}") from exc


async def _call_anthropic(
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    image_bytes: Optional[bytes],
    image_mime: str,
) -> str:
    url = "https://api.anthropic.com/v1/messages"
    content: list = []
    if image_bytes is not None:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image_mime,
                    "data": base64.b64encode(image_bytes).decode("utf-8"),
                },
            }
        )
    content.append({"type": "text", "text": user_prompt})
    payload = {
        "model": model,
        "max_tokens": 1024,
        "temperature": 0.3,
        "system": system_prompt,
        "messages": [{"role": "user", "content": content}],
    }
    resp = await client.post(
        url,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        json=payload,
    )
    if resp.status_code >= 400:
        raise LLMError(f"Anthropic API error ({resp.status_code}): {resp.text[:250]}")
    data = resp.json()
    try:
        return data["content"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Unexpected Anthropic response format: {exc}") from exc


def _mock_response(system_prompt: str, user_prompt: str, has_image: bool) -> str:
    """Offline mock fallback when LLM_PROVIDER=mock (useful for local testing without a key)."""
    if has_image or "TRANSCRIBE_JSON" in system_prompt:
        return json.dumps(
            {
                "question_human": "Solve: 3x - 7 = 2x + 5",
                "question_sympy": "3*x - 7 = 2*x + 5",
                "problem_type": "equation",
                "steps": [
                    {"line_no": 1, "human_text": "3x - 7 = 2x + 5", "sympy_expr": "3*x - 7 = 2*x + 5", "confidence": 0.96, "y_pct": 24},
                    {"line_no": 2, "human_text": "3x - 2x = 5 - 7", "sympy_expr": "3*x - 2*x = 5 - 7", "confidence": 0.94, "y_pct": 44},
                    {"line_no": 3, "human_text": "x = -2", "sympy_expr": "x = -2", "confidence": 0.95, "y_pct": 64},
                ],
                "final_answer": "x = -2",
                "image_quality": "good",
            }
        )
    if "TEACH_PINTU" in system_prompt:
        return (
            "Pintu: Oh! Wait, when I moved -7 across the '=' sign, I kept it as -7. "
            "But why do I have to change its sign when it jumps to the other side?"
        )
    return (
        "Nice work on your first line! Look closely at the circled line: "
        "if we plug your x back into the original equation, both sides don't match. "
        "What do you get on the left side when you substitute your x?"
    )
