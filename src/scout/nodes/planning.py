"""Planning nodes: plan_search (LLM), approve_plan (interrupt), and broaden_search (rule-based)."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import get_settings
from scout.llm import get_fast_model, invoke_llm
from scout.prompts import PLAN_SEARCH_PROMPT
from scout.schemas import SearchPlan
from scout.state import AgentState

_SENIORITY_PREFIXES = ("senior ", "sr ", "junior ", "jr ", "lead ", "staff ", "principal ")


def plan_search(state: AgentState) -> dict:
    """Generate a structured SearchPlan from parsed role/location fields."""
    settings = get_settings()
    role = (state.get("role") or state.get("raw_request") or "").strip()
    location = (state.get("location") or "").strip()
    country = (state.get("country") or settings.default_country).strip().lower()
    seniority = state.get("seniority") or "any"
    work_mode = state.get("work_mode") or "any"

    details = (
        f"Role: {role}\n"
        f"Location: {location or '(country-wide)'}\n"
        f"Country code: {country}\n"
        f"Seniority: {seniority}\n"
        f"Work mode: {work_mode}\n"
        f"Target postings: {settings.target_postings}"
    )

    model = get_fast_model().with_structured_output(SearchPlan)
    plan: SearchPlan = invoke_llm(
        model,
        [
            SystemMessage(content=PLAN_SEARCH_PROMPT),
            HumanMessage(content=details),
        ],
    )

    variants = [v.strip() for v in plan.title_variants if v.strip()][:3]
    if not variants:
        variants = [role]

    clean_plan = SearchPlan(
        title_variants=variants,
        location=plan.location.strip() if plan.location else location,
        country=(plan.country or country).strip().lower(),
        max_days_old=max(1, plan.max_days_old or 30),
        target_postings=max(1, plan.target_postings or settings.target_postings),
    )

    return {
        "search_plan": clean_plan,
        "run_notes": [
            (
                f"Planned search: titles={clean_plan.title_variants}, "
                f"where='{clean_plan.location}', country={clean_plan.country}, "
                f"days={clean_plan.max_days_old}, target={clean_plan.target_postings}."
            )
        ],
    }


def _apply_plan_edits(plan: SearchPlan, edits: dict) -> SearchPlan:
    """Apply optional user edits to a SearchPlan, keeping valid defaults."""
    raw_variants = edits.get("title_variants") or plan.title_variants
    if isinstance(raw_variants, str):
        raw_variants = [v.strip() for v in raw_variants.split(",")]
    variants = [str(v).strip() for v in raw_variants if str(v).strip()] or plan.title_variants
    return SearchPlan(
        title_variants=variants[:4],
        location=str(edits.get("location", plan.location)).strip(),
        country=str(edits.get("country", plan.country)).strip().lower() or plan.country,
        max_days_old=max(1, int(edits.get("max_days_old", plan.max_days_old))),
        target_postings=max(1, int(edits.get("target_postings", plan.target_postings))),
    )


def approve_plan(state: AgentState) -> dict:
    """Optional second HITL pause: let the user approve or edit the SearchPlan."""
    settings = get_settings()
    plan = state["search_plan"]
    if not settings.enable_plan_approval:
        return {"plan_approved": True}

    # No side effects before interrupt(): LangGraph re-runs this node from start on resume.
    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})

    edit_keys = ("title_variants", "location", "country", "max_days_old", "target_postings")
    if isinstance(decision, dict) and any(k in decision for k in edit_keys):
        edited = _apply_plan_edits(plan, decision)
        return {
            "search_plan": edited,
            "plan_approved": True,
            "run_notes": [
                f"Search plan edited by user: titles={edited.title_variants}, where='{edited.location}'."
            ],
        }

    return {
        "plan_approved": True,
        "run_notes": ["Search plan approved by user."],
    }


def _strip_seniority_prefix(title: str) -> str:
    """Drop leading seniority words (e.g. 'Senior Data Analyst' -> 'Data Analyst')."""
    lowered = title.strip().lower()
    for prefix in _SENIORITY_PREFIXES:
        if lowered.startswith(prefix):
            return title.strip()[len(prefix) :].strip()
    return title.strip()


def broaden_search(state: AgentState) -> dict:
    """Loosen search parameters when too few relevant postings were found."""
    settings = get_settings()
    plan = state["search_plan"]
    next_retry = int(state.get("retries") or 0) + 1
    variants = list(plan.title_variants)
    location = plan.location
    max_days_old = plan.max_days_old
    seniority = state.get("seniority")
    changes: list[str] = []

    if next_retry == 1:
        # Retry 1: extend date range and add broader title variants.
        new_days = max(max_days_old * 2, 60)
        if new_days != max_days_old:
            max_days_old = new_days
            changes.append(f"extended max_days_old to {max_days_old}")

        for title in list(variants):
            base = _strip_seniority_prefix(title)
            if base and base.lower() not in {v.lower() for v in variants}:
                variants.append(base)
        # If still only 1 variant and multi-word, add the last 2 words as a broader variant.
        if len(variants) == 1:
            words = variants[0].split()
            if len(words) > 2:
                shorter = " ".join(words[-2:])
                variants.append(shorter)
        if len(variants) > len(plan.title_variants):
            changes.append(f"added title variants {variants[len(plan.title_variants) :]}")
    else:
        # Retry 2: widen location (city -> state/country-wide) and drop seniority filter.
        if "," in location:
            widened = location.split(",", 1)[1].strip()
            changes.append(f"widened location from '{location}' to '{widened or 'country-wide'}'")
            location = widened
        elif location:
            changes.append(f"widened location from '{location}' to country-wide")
            location = ""
        if seniority:
            changes.append(f"dropped seniority filter '{seniority}'")
            seniority = None

    new_plan = SearchPlan(
        title_variants=variants[:4],
        location=location,
        country=plan.country,
        max_days_old=max_days_old,
        target_postings=plan.target_postings,
    )
    summary = ", ".join(changes) if changes else "re-running fetch with current plan"
    note = f"Broadened search (retry {next_retry}): {summary}."

    # Append a new HumanMessage so fetch_postings starts a fresh tool-call budget.
    round_prompt = HumanMessage(
        content=(
            f"Broadened retry {next_retry}/{settings.max_retries}. Fetch more postings.\n"
            f"Title variants: {new_plan.title_variants}\n"
            f"Location: '{new_plan.location or '(country-wide)'}'\n"
            f"Country: '{new_plan.country}'\n"
            f"Max days old: {new_plan.max_days_old}\n"
            f"Max tool calls allowed this round: {settings.max_tool_calls_per_fetch}."
        )
    )

    return {
        "search_plan": new_plan,
        "seniority": seniority,
        "retries": next_retry,
        "messages": [round_prompt],
        "run_notes": [note],
    }
