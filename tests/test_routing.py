"""Unit tests for all conditional-edge routing functions (no LLM, no network)."""

import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Send

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scout.config import Settings
from scout.routing import route_after_assess, route_after_clean, route_after_fetch


def test_route_after_assess():
    assert route_after_assess({"clarify_questions": [], "clarify_rounds": 0}) == "plan_search"
    assert (
        route_after_assess({"clarify_questions": ["Which city?"], "clarify_rounds": 0})
        == "ask_user"
    )
    assert (
        route_after_assess({"clarify_questions": ["Which city?"], "clarify_rounds": 1})
        == "ask_user"
    )
    assert (
        route_after_assess({"clarify_questions": ["Which city?"], "clarify_rounds": 2})
        == "plan_search"
    )


def test_route_after_fetch():
    settings = Settings(max_tool_calls_per_fetch=2)
    tc1 = AIMessage(
        content="",
        tool_calls=[{"name": "search_jobs", "args": {"what": "Analyst"}, "id": "1"}],
    )
    tc3 = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_jobs", "args": {"what": "Analyst", "page": 1}, "id": "1"},
            {"name": "search_jobs", "args": {"what": "Analyst", "page": 2}, "id": "2"},
            {"name": "search_jobs", "args": {"what": "Analyst", "page": 3}, "id": "3"},
        ],
    )
    done_msg = AIMessage(content="Finished.")

    with patch("scout.routing.get_settings", return_value=settings):
        assert route_after_fetch({"messages": [HumanMessage(content="go"), tc1]}) == "fetch_tools"
        assert (
            route_after_fetch({"messages": [HumanMessage(content="go"), tc3]})
            == "clean_postings"
        )
        assert (
            route_after_fetch({"messages": [HumanMessage(content="go"), done_msg]})
            == "clean_postings"
        )


def test_route_after_clean_broadens_or_fans_out():
    settings = Settings(min_postings=15, max_retries=2, batch_size=2)
    few = [{"id": str(i)} for i in range(5)]
    enough = [{"id": str(i)} for i in range(5)]
    many = [{"id": str(i)} for i in range(20)]

    with patch("scout.routing.get_settings", return_value=settings):
        # Too few and retries < 2 -> broaden_search
        assert route_after_clean({"postings": few, "retries": 0}) == "broaden_search"
        assert route_after_clean({"postings": few, "retries": 1}) == "broaden_search"

        # Too few and retries used up -> Send batches anyway
        sends_thin = route_after_clean({"postings": enough, "retries": 2, "role": "Analyst"})
        assert isinstance(sends_thin, list)
        assert all(isinstance(s, Send) for s in sends_thin)
        assert len(sends_thin) == 3  # 5 items / batch_size 2 -> 3 batches

        # 0 postings after retries -> merge_analysis (no empty Send list)
        assert route_after_clean({"postings": [], "retries": 2}) == "merge_analysis"

        # Enough postings -> Send batches
        sends_ok = route_after_clean({"postings": many, "retries": 0, "role": "Data Analyst"})
        assert isinstance(sends_ok, list)
        assert len(sends_ok) == 10
        assert sends_ok[0].node == "analyse_batch"
        assert sends_ok[0].arg["batch_index"] == 0
