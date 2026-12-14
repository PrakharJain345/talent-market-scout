"""LLM factory and rate-limit / retry wrapper.

All provider-specific setup stays in this file so swapping providers later
is a config and single-file change.
"""

import threading
import time
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from scout.config import get_settings


class StructuredOutputError(Exception):
    """Raised when structured output fails after retries and optional fallback."""

# Module-level concurrency and pacing guards for free-tier Gemini rate limits.
_settings = get_settings()
_llm_semaphore = threading.Semaphore(max(1, _settings.max_concurrency))
_rate_lock = threading.Lock()
_last_call_ts = 0.0


def get_fast_model() -> BaseChatModel:
    """Return the fast/cheap model for parsing, planning, and batch extraction."""
    settings = get_settings()
    return init_chat_model(
        settings.fast_model,
        model_provider="google_genai",
        temperature=0,
    )


def get_brief_model() -> BaseChatModel:
    """Return the stronger model for tool-calling fetch loops and brief writing."""
    settings = get_settings()
    return init_chat_model(
        settings.brief_model,
        model_provider="google_genai",
        temperature=0.2,
    )


def get_fallback_model() -> BaseChatModel | None:
    """Return an optional fallback model if FALLBACK_MODEL is configured."""
    settings = get_settings()
    if not settings.fallback_model:
        return None
    return init_chat_model(
        settings.fallback_model,
        model_provider="google_genai",
        temperature=0,
    )


def _is_retryable_llm_error(exc: BaseException) -> bool:
    """Retry on rate limits (429 / ResourceExhausted) and transient server errors."""
    text = f"{type(exc).__name__}: {exc}".lower()
    retry_markers = (
        "429",
        "resourceexhausted",
        "resource_exhausted",
        "rate limit",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
    )
    return any(marker in text for marker in retry_markers)


def _pace_llm_call() -> None:
    """Enforce a small minimum gap between LLM calls to stay under free-tier RPM."""
    global _last_call_ts
    min_delay = get_settings().llm_min_delay_seconds
    if min_delay <= 0:
        return
    with _rate_lock:
        now = time.monotonic()
        wait_for = min_delay - (now - _last_call_ts)
        if wait_for > 0:
            time.sleep(wait_for)
        _last_call_ts = time.monotonic()


@retry(
    retry=retry_if_exception(_is_retryable_llm_error),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def invoke_llm(runnable: Any, payload: Any) -> Any:
    """Invoke a LangChain model or structured runnable with concurrency, pacing, and 429 retry."""
    with _llm_semaphore:
        _pace_llm_call()
        return runnable.invoke(payload)


def invoke_structured_with_fallback(
    schema: type[Any],
    payload: Any,
    *,
    use_brief_model: bool = False,
) -> Any:
    """Invoke structured output with up to 2 malformed-output retries, then FALLBACK_MODEL."""
    primary = get_brief_model() if use_brief_model else get_fast_model()
    last_exc: Exception | None = None

    for _attempt in range(3):
        try:
            result = invoke_llm(primary.with_structured_output(schema), payload)
            if result is None:
                raise ValueError(f"Model returned None for {schema.__name__}.")
            return result
        except (ValidationError, OutputParserException, ValueError, TypeError) as exc:
            last_exc = exc

    fallback = get_fallback_model()
    if fallback is not None:
        try:
            result = invoke_llm(fallback.with_structured_output(schema), payload)
            if result is None:
                raise ValueError(f"Fallback model returned None for {schema.__name__}.")
            return result
        except (ValidationError, OutputParserException, ValueError, TypeError, RuntimeError) as exc:
            last_exc = exc

    raise StructuredOutputError(
        f"Structured output for {schema.__name__} failed after retries: {last_exc}"
    )
