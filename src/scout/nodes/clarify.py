"""Clarification nodes: assess_request (LLM) and ask_user (LangGraph interrupt)."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import get_settings
from scout.llm import get_fast_model, invoke_llm
from scout.prompts import ASSESS_REQUEST_PROMPT
from scout.schemas import ClarityCheck
from scout.state import AgentState
from scout.tools.jobs import get_currency_for_country


def assess_request(state: AgentState) -> dict:
    """Parse the request and decide if clarifying questions are needed."""
    settings = get_settings()
    raw_request = state.get("raw_request", "")
    prev_questions = state.get("clarify_questions") or []
    prev_answers = state.get("clarify_answers") or []
    rounds = int(state.get("clarify_rounds") or 0)

    context_lines = [f"Original request: {raw_request}"]
    if prev_questions:
        context_lines.append(f"Questions previously asked: {prev_questions}")
    if prev_answers:
        context_lines.append(f"User answers so far: {prev_answers}")

    model = get_fast_model().with_structured_output(ClarityCheck)
    result: ClarityCheck = invoke_llm(
        model,
        [
            SystemMessage(content=ASSESS_REQUEST_PROMPT),
            HumanMessage(content="\n".join(context_lines)),
        ],
    )

    country = (result.country or state.get("country") or settings.default_country).strip().lower()
    currency = (
        result.currency.strip().upper()
        or state.get("currency")
        or get_currency_for_country(country)
        or None
    )
    role = result.role.strip() or state.get("role") or ""
    location = result.location.strip() or state.get("location") or ""
    seniority = result.seniority.strip() or state.get("seniority") or None
    work_mode = result.work_mode.strip().lower() or state.get("work_mode") or None

    questions = [] if result.is_clear else [q.strip() for q in result.questions if q.strip()][:3]
    if not result.is_clear and not questions:
        questions = [
            "Which specific job title or specialization are you hiring for?",
            "Which city or region should we focus on (or is it remote)?",
        ]

    assumptions = list(result.assumptions)
    run_notes: list[str] = []

    if result.is_clear:
        run_notes.append(f"Request clear: role='{role}', location='{location}', country='{country}'.")
    elif rounds >= 2:
        # After 2 clarification rounds, fall back to a best-effort interpretation and log it.
        if not role:
            role = raw_request
        assumption = (
            f"Request remained ambiguous after {rounds} clarification rounds; "
            f"proceeding with role='{role}', location='{location or 'country-wide'}', country='{country}'."
        )
        assumptions.append(assumption)
        run_notes.append(assumption)
    else:
        run_notes.append(f"Request needs clarification ({len(questions)} question(s)).")

    return {
        "role": role,
        "location": location,
        "country": country,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "clarify_questions": questions,
        "assumptions": assumptions,
        "run_notes": run_notes,
    }


def ask_user(state: AgentState) -> dict:
    """Pause via interrupt() to collect clarifying answers from the user.

    Important: no side effects before interrupt(), because LangGraph re-runs
    this node from the top when resumed with Command(resume=...).
    """
    questions = state.get("clarify_questions") or []
    answer_payload = interrupt({"questions": questions})

    if isinstance(answer_payload, list):
        new_answers = [str(item).strip() for item in answer_payload if str(item).strip()]
    else:
        text = str(answer_payload).strip()
        new_answers = [text] if text else []

    existing_answers = list(state.get("clarify_answers") or [])
    rounds = int(state.get("clarify_rounds") or 0) + 1

    return {
        "asked_questions": questions,
        "clarify_answers": existing_answers + new_answers,
        "clarify_rounds": rounds,
        "run_notes": [f"Clarification round {rounds} answered."],
    }
