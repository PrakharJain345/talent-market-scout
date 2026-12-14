"""LangGraph state schema with reducers for loops and parallel fan-out."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import BatchResult, MarketBrief, MarketStats, SearchPlan


class AgentState(TypedDict, total=False):
    """Shared state passed between all nodes in the Scout StateGraph."""

    # Input
    raw_request: str
    role: str
    location: str
    country: str  # Adzuna country code, e.g. "in", "us"
    seniority: str | None
    work_mode: str | None  # remote / onsite / hybrid
    currency: str | None

    # Clarification
    clarify_questions: list[str]
    asked_questions: Annotated[list[str], operator.add]
    clarify_answers: list[str]
    clarify_rounds: int
    assumptions: Annotated[list[str], operator.add]

    # Plan and fetching
    search_plan: SearchPlan
    plan_approved: bool
    messages: Annotated[list[AnyMessage], add_messages]  # model + tool loop
    raw_postings: Annotated[list[dict], operator.add]
    postings: list[dict]  # after dedupe and relevance filter
    retries: int
    fetch_errors: Annotated[list[str], operator.add]

    # Analysis
    batch_results: Annotated[list[BatchResult], operator.add]  # reducer for Send fan-out
    stats: MarketStats  # computed in Python

    # Output
    brief: MarketBrief
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]
