"""OpenAI-compatible client for local Ollama. Do not follow redirects with document data."""

import logging

import httpx
from openai import OpenAI, OpenAIError

from backend.config import settings

logger = logging.getLogger(__name__)


def get_client(timeout: float = 90) -> OpenAI:
    return OpenAI(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,
        http_client=httpx.Client(follow_redirects=False, trust_env=False),
        timeout=httpx.Timeout(timeout, connect=5),
        max_retries=0,
    )


def chat(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0,
    max_tokens: int = 2048,
    json_mode: bool = False,
) -> str:
    options = {"response_format": {"type": "json_object"}} if json_mode else {}
    with get_client(timeout=settings.ollama_timeout_seconds) as client:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **options,
        )
    if not response.choices or not response.choices[0].message:
        raise ValueError("Missing completion")
    return response.choices[0].message.content or ""


def configured_models() -> list[str]:
    return list(dict.fromkeys([settings.model_extraction, settings.model_explanation]))


def warmup_all() -> None:
    """Best effort. Readiness is checked separately so a restart can recover."""
    for model in configured_models():
        try:
            chat("Ответь одним словом.", "Готов?", model=model, max_tokens=1)
        except (OpenAIError, ValueError) as exc:
            logger.warning("Ollama warmup failed (%s)", type(exc).__name__)


def models_available() -> bool:
    """Probe the current model inventory without starting a generation."""
    try:
        with get_client(timeout=3) as client:
            installed = {item.id for item in client.models.list().data}
        return all(name in installed or f"{name}:latest" in installed for name in configured_models())
    except (OpenAIError, ValueError, TypeError, AttributeError):
        return False
