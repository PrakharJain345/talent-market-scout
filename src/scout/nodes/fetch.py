"""Fetching and cleaning nodes: tool-calling loop, custom tool node, dedupe + relevance filter."""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scout.config import get_settings
from scout.llm import get_brief_model, invoke_llm
from scout.prompts import FETCH_POSTINGS_SYSTEM_PROMPT
from scout.state import AgentState
from scout.tools.jobs import search_jobs

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def count_round_tool_calls(messages: list) -> int:
    """Count tool calls issued since the most recent HumanMessage (the start of this round)."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    recent = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
    total = 0
    for msg in recent:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            total += len(msg.tool_calls)
    return total


def fetch_postings(state: AgentState) -> dict:
    """Model node with search_jobs bound; decides which job searches/pages to call."""
    settings = get_settings()
    plan = state["search_plan"]
    messages = list(state.get("messages") or [])
    raw_postings = state.get("raw_postings") or []
    max_calls = settings.max_tool_calls_per_fetch

    new_messages = []
    # Kick off a round prompt if no HumanMessage exists yet (or when starting a new round).
    if not any(isinstance(m, HumanMessage) for m in messages):
        kickoff = HumanMessage(
            content=(
                f"Fetch up to {plan.target_postings} postings.\n"
                f"Title variants: {plan.title_variants}\n"
                f"Location: '{plan.location}'\n"
                f"Country: '{plan.country}'\n"
                f"Max days old: {plan.max_days_old}\n"
                f"Max tool calls allowed this round: {max_calls}."
            )
        )
        messages.append(kickoff)
        new_messages.append(kickoff)

    calls_used = count_round_tool_calls(messages)
    remaining = max_calls - calls_used
    if remaining <= 0 or len(raw_postings) >= plan.target_postings:
        stop_msg = AIMessage(
            content=(
                f"Stopping fetch loop (fetched={len(raw_postings)}, "
                f"tool_calls_used={calls_used}/{max_calls})."
            )
        )
        new_messages.append(stop_msg)
        return {"messages": new_messages}

    model_with_tools = get_brief_model().bind_tools([search_jobs])
    response: AIMessage = invoke_llm(
        model_with_tools,
        [SystemMessage(content=FETCH_POSTINGS_SYSTEM_PROMPT), *messages],
    )

    # Cap tool_calls returned in one turn to the remaining round budget.
    if response.tool_calls and len(response.tool_calls) > remaining:
        response = AIMessage(
            content=response.content,
            tool_calls=response.tool_calls[:remaining],
            id=response.id,
        )

    new_messages.append(response)
    return {"messages": new_messages}


def fetch_tool_node(state: AgentState) -> dict:
    """Custom tool node: stores full postings in state and returns only a short summary."""
    messages = state.get("messages") or []
    last_msg = messages[-1] if messages else None
    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return {}

    tool_messages: list[ToolMessage] = []
    new_postings: list[dict] = []
    new_errors: list[str] = []
    notes: list[str] = []

    for tc in last_msg.tool_calls:
        if tc["name"] != search_jobs.name:
            tool_messages.append(
                ToolMessage(
                    content=f"Unknown tool '{tc['name']}'.",
                    tool_call_id=tc["id"],
                    name=tc["name"],
                )
            )
            continue

        result = search_jobs.invoke(tc["args"])
        if result.get("ok"):
            postings = result.get("postings") or []
            new_postings.extend(postings)
            titles = [p.get("title", "") for p in postings[:3] if p.get("title")]
            summary = (
                f"Fetched {len(postings)} postings "
                f"(total_available={result.get('total_available', 0)}, "
                f"cached={result.get('cached', False)}). "
                f"Sample titles: {', '.join(titles) or 'none'}."
            )
        else:
            err = result.get("error") or "Unknown search_jobs error."
            new_errors.append(err)
            notes.append(f"Fetch error: {err}")
            summary = f"Error fetching postings: {err}"

        tool_messages.append(
            ToolMessage(
                content=summary,
                tool_call_id=tc["id"],
                name=tc["name"],
            )
        )

    update: dict = {
        "messages": tool_messages,
        "raw_postings": new_postings,
        "fetch_errors": new_errors,
    }
    if notes:
        update["run_notes"] = notes
    return update


def _tokenize_title(text: str) -> list[str]:
    """Extract meaningful lowercase words from a job title."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) >= 2 and w not in _STOP_WORDS]


def _is_title_relevant(posting_title: str, target_titles: list[str]) -> bool:
    """Keep postings whose title shares the core role keywords from the search plan."""
    title_words = set(_tokenize_title(posting_title))
    if not title_words:
        return False

    for target in target_titles:
        tokens = _tokenize_title(target)
        if not tokens:
            continue
        if len(tokens) == 1:
            if tokens[0] in title_words:
                return True
        else:
            # Require the head noun (last token, e.g. 'analyst') plus at least half the tokens.
            head = tokens[-1]
            matches = sum(1 for tok in tokens if tok in title_words)
            if head in title_words and matches >= max(1, len(tokens) // 2):
                return True
            if all(tok in title_words for tok in tokens):
                return True
    return False


def clean_postings(state: AgentState) -> dict:
    """Deduplicate raw postings and apply a simple title relevance filter."""
    raw = state.get("raw_postings") or []
    plan = state.get("search_plan")
    target_titles = list(plan.title_variants) if plan else []
    role = (state.get("role") or "").strip()
    if role and role not in target_titles:
        target_titles.insert(0, role)

    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    deduped: list[dict] = []

    for posting in raw:
        pid = str(posting.get("id") or "").strip()
        dedupe_key = (
            str(posting.get("title") or "").strip().lower(),
            str(posting.get("company") or "").strip().lower(),
            str(posting.get("location") or "").strip().lower(),
        )
        if pid and pid in seen_ids:
            continue
        if dedupe_key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(dedupe_key)
        deduped.append(posting)

    if target_titles:
        cleaned = [p for p in deduped if _is_title_relevant(p.get("title", ""), target_titles)]
    else:
        cleaned = deduped

    settings = get_settings()
    retries = int(state.get("retries") or 0)
    notes = [
        (
            f"Cleaned postings: {len(raw)} fetched -> "
            f"{len(deduped)} unique -> {len(cleaned)} relevant."
        )
    ]
    if len(cleaned) < settings.min_postings and retries >= settings.max_retries:
        notes.append(
            f"Thin data: only {len(cleaned)} relevant postings found after {retries} retries."
        )

    return {
        "postings": cleaned,
        "run_notes": notes,
    }
