"""Image preprocessing (Pillow) and vision transcription with strict Pydantic validation."""

from __future__ import annotations

import io
import json
import re
from typing import Tuple

from PIL import Image
from pydantic import ValidationError

from app.llm import call_llm
from app.prompts import TRANSCRIBE_SYSTEM_PROMPT
from app.schemas import TranscriptionResult

MAX_IMAGE_DIM = 1280


def resize_image_if_needed(raw_bytes: bytes) -> Tuple[bytes, str]:
    """Resize uploaded photo to <= 1280px max dimension and normalize to JPEG."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Could not open image file. Please upload a valid PNG or JPG photo.") from exc

    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    w, h = img.size
    if max(w, h) > MAX_IMAGE_DIM:
        img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88)
    return out.getvalue(), "image/jpeg"


def _extract_json_blob(text: str) -> str:
    """Strip markdown code fences if the LLM wrapped JSON in ```json ... ```."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    return cleaned


async def transcribe_attempt(raw_image_bytes: bytes) -> TranscriptionResult:
    """Transcribe a handwritten maths photo into numbered SymPy-parsable steps.

    Strict JSON validated with Pydantic; performs one retry on invalid JSON.
    """
    img_bytes, mime = resize_image_if_needed(raw_image_bytes)
    user_prompt = "Read the question and every handwritten step from this photo."

    last_error: Exception | None = None
    for attempt in range(2):  # initial attempt + 1 retry on invalid JSON
        prompt_to_send = user_prompt
        if attempt == 1 and last_error is not None:
            prompt_to_send = (
                f"{user_prompt}\n\nYour previous output was invalid JSON ({last_error}). "
                "Return ONLY valid JSON matching the exact schema."
            )
        raw_reply = await call_llm(
            system_prompt=TRANSCRIBE_SYSTEM_PROMPT,
            user_prompt=prompt_to_send,
            image_bytes=img_bytes,
            image_mime=mime,
            json_mode=True,
        )
        try:
            blob = _extract_json_blob(raw_reply)
            data = json.loads(blob)
            return TranscriptionResult.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc

    raise ValueError(f"Could not read the photo into valid steps after retry: {last_error}")
