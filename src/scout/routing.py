"""Conditional-edge routing functions for the Scout StateGraph."""

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.types import Send

from scout.config import get_settings
from scout.nodes.fetch import count_round_tool_calls
from scout.state import AgentState


def route_after_assess(state: AgentState) -> Literal["plan_search", "ask_user"]:
    """Route to ask_user if ambiguous and rounds < 2; otherwise proceed to plan_search."""
    questions = state.get("clarify_questions") or []
    rounds = int(state.get("clarify_rounds") or 0)

    if not questions:
        return "plan_search"
    if rounds < 2:
        return "ask_user"
    return "plan_search"


def route_after_fetch(state: AgentState) -> Literal["fetch_tools", "clean_postings"]:
    """Continue to custom tool node if model emitted tool_calls within budget."""
    settings = get_settings()
    messages = state.get("messages") or []
    last_msg = messages[-1] if messages else None

    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return "clean_postings"
    if count_round_tool_calls(messages) > settings.max_tool_calls_per_fetch:
        return "clean_postings"
    return "fetch_tools"


def route_after_clean(state: AgentState) -> str | list[Send]:
    """Broaden search if too few postings and retries remain; else fan out batches via Send."""
    settings = get_settings()
    postings = state.get("postings") or []
    retries = int(state.get("retries") or 0)

    if len(postings) < settings.min_postings and retries < settings.max_retries:
        return "broaden_search"

    if not postings:
        return "merge_analysis"

    batch_size = max(1, settings.batch_size)
    role = state.get("role") or ""
    return [
        Send(
            "analyse_batch",
            {
                "batch": postings[i : i + batch_size],
                "role": role,
                "batch_index": i // batch_size,
            },
        )
        for i in range(0, len(postings), batch_size)
    ]
