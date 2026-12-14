"""Intake node: initializes defaults for a new hiring request."""

from scout.config import get_settings
from scout.state import AgentState


def intake(state: AgentState) -> dict:
    """Normalize the raw user request and initialize Phase 1 state defaults."""
    settings = get_settings()
    raw_request = (state.get("raw_request") or "").strip()

    return {
        "raw_request": raw_request,
        "country": (state.get("country") or settings.default_country).lower(),
        "clarify_questions": list(state.get("clarify_questions") or []),
        "clarify_answers": list(state.get("clarify_answers") or []),
        "clarify_rounds": int(state.get("clarify_rounds") or 0),
        "postings": list(state.get("postings") or []),
        "retries": int(state.get("retries") or 0),
        "run_notes": [f"Intake received request: '{raw_request}'."],
    }
