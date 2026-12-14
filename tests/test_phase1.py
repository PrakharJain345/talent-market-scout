"""Phase 1 unit and graph tests (no live LLM or network calls)."""

import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import respx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

# Ensure src/ is importable when running `pytest` from repo root.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scout.config import Settings
from scout.graph import build_graph
from scout.nodes.fetch import clean_postings
from scout.routing import route_after_assess, route_after_fetch
from scout.schemas import (
    BatchExtraction,
    ClarityCheck,
    HiringOutlook,
    Insight,
    MarketBrief,
    PostingExtraction,
    Recommendation,
    RunNotes,
    SearchPlan,
)
from scout.tools.jobs import get_currency_for_country, search_jobs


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
    msg_with_calls = AIMessage(
        content="",
        tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst"}, "id": "tc1"}],
    )
    msg_no_calls = AIMessage(content="Done.")

    assert (
        route_after_fetch({"messages": [HumanMessage(content="go"), msg_with_calls]})
        == "fetch_tools"
    )
    assert (
        route_after_fetch({"messages": [HumanMessage(content="go"), msg_no_calls]})
        == "clean_postings"
    )


def test_clean_postings_dedupes_and_filters():
    raw = [
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "2", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "3", "title": "Senior Data Analyst", "company": "Beta", "location": "Bangalore"},
        {"id": "4", "title": "Delivery Driver", "company": "Gamma", "location": "Bangalore"},
    ]
    out = clean_postings(
        {
            "raw_postings": raw,
            "search_plan": SearchPlan(
                title_variants=["Data Analyst"],
                location="Bangalore",
                country="in",
            ),
        }
    )
    titles = [p["title"] for p in out["postings"]]
    assert titles == ["Data Analyst", "Senior Data Analyst"]


def test_search_jobs_caches_and_handles_errors(tmp_path: Path):
    test_settings = Settings(
        adzuna_app_id="test_id",
        adzuna_app_key="test_key",
        cache_dir=tmp_path,
    )
    sample_payload = {
        "count": 1,
        "results": [
            {
                "id": "101",
                "title": "Data Analyst",
                "company": {"display_name": "Acme"},
                "location": {"display_name": "Bangalore"},
                "salary_min": 800000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
                "created": "2026-12-01T10:00:00Z",
                "description": "SQL and Python required.",
                "redirect_url": "https://example.com/101",
            }
        ],
    }

    with (
        patch("scout.tools.jobs.get_settings", return_value=test_settings),
        respx.mock(assert_all_called=False) as router,
    ):
        route = router.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            return_value=httpx.Response(200, json=sample_payload)
        )
        first = search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )
        second = search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    assert first["ok"] is True
    assert first["cached"] is False
    assert len(first["postings"]) == 1
    assert first["postings"][0]["currency"] == "INR"
    assert second["ok"] is True
    assert second["cached"] is True
    assert route.call_count == 1  # Second call hit .cache/

    assert get_currency_for_country("us") == "USD"
    unsupported = search_jobs.invoke({"what": "Analyst", "where": "Tokyo", "country": "jp"})
    assert unsupported["ok"] is False


def test_search_jobs_returns_error_after_429_retries(tmp_path: Path):
    test_settings = Settings(
        adzuna_app_id="test_id",
        adzuna_app_key="test_key",
        cache_dir=tmp_path,
    )
    with (
        patch("scout.tools.jobs.get_settings", return_value=test_settings),
        patch("tenacity.nap.time.sleep", return_value=None),
        respx.mock() as router,
    ):
        route = router.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            return_value=httpx.Response(429)
        )
        res = search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    assert res["ok"] is False
    assert "429" in res["error"]
    assert route.call_count == 3


class _FakeRunnable:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, payload):
        return self._fn(payload)


class _FakeModel:
    def __init__(self, structured_fn=None, tool_fn=None):
        self._structured_fn = structured_fn
        self._tool_fn = tool_fn

    def with_structured_output(self, schema):
        return _FakeRunnable(lambda payload: self._structured_fn(schema, payload))

    def bind_tools(self, tools):
        return _FakeRunnable(self._tool_fn)


def _mock_structured_phase2(schema, payload, *, use_brief_model=False):
    if schema is BatchExtraction:
        return BatchExtraction(
            extractions=[
                PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL"]),
                PostingExtraction(posting_id="10", is_relevant=True, skills=["Python"]),
            ]
        )
    if schema is MarketBrief:
        return MarketBrief(
            summary="Test summary.",
            insights=[Insight(statement="Test insight.", confidence="Low", postings_count=1)],
            recommendations=Recommendation(
                suggested_title="Test Role",
                salary_band="Not enough disclosed salary data",
                top_skills=["SQL"],
            ),
            hiring_outlook=HiringOutlook(rating="Competitive", reason="Demand-side proxy."),
            run_notes=RunNotes(
                questions_asked=[],
                answers_given=[],
                postings_fetched=1,
                postings_analysed=1,
                retries_used=0,
                assumptions=[],
                errors=[],
            ),
        )
    raise AssertionError(f"Unexpected schema: {schema}")


def test_graph_clear_request_skips_pause(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fetch_turns = {"n": 0}

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(
                is_clear=True,
                role="Data Analyst",
                location="Bangalore",
                country="in",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst"],
                location="Bangalore",
                country="in",
                max_days_old=30,
                target_postings=50,
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def fake_fetch_model(messages):
        fetch_turns["n"] += 1
        if fetch_turns["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                        "id": "call_1",
                    }
                ],
            )
        return AIMessage(content="Fetched all requested postings.")

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=fake_fetch_model)
    fake_tool_result = {
        "ok": True,
        "error": "",
        "postings": [
            {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"id": "2", "title": "Chef", "company": "FoodCo", "location": "Bangalore"},
        ],
        "total_available": 2,
        "cached": False,
    }

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.fetch_adzuna_jobs", return_value=fake_tool_result),
        patch(
            "scout.nodes.analyse.invoke_structured_with_fallback",
            side_effect=_mock_structured_phase2,
        ),
        patch(
            "scout.nodes.brief.invoke_structured_with_fallback",
            side_effect=_mock_structured_phase2,
        ),
        patch("scout.routing.get_settings", return_value=Settings(min_postings=1)),
    ):
        graph = build_graph()
        out = graph.invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            {"configurable": {"thread_id": "clear-1"}},
        )

    assert "__interrupt__" not in out
    assert len(out["raw_postings"]) == 2
    assert len(out["postings"]) == 1
    assert out["postings"][0]["title"] == "Data Analyst"
    # ToolMessage sent to model must be a short summary, not raw JSON dump.
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "Fetched 2 postings" in tool_msgs[0].content


def test_graph_ambiguous_request_pauses_and_resumes(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assess_calls = {"n": 0}
    fetch_turns = {"n": 0}

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            assess_calls["n"] += 1
            if assess_calls["n"] == 1:
                return ClarityCheck(
                    is_clear=False,
                    role="Engineer",
                    location="Texas",
                    country="us",
                    questions=["Which type of engineer?", "Whole state or a specific city?"],
                )
            return ClarityCheck(
                is_clear=True,
                role="Software Engineer",
                location="Austin",
                country="us",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Software Engineer"],
                location="Austin",
                country="us",
                max_days_old=30,
                target_postings=50,
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def fake_fetch_model(messages):
        fetch_turns["n"] += 1
        if fetch_turns["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Software Engineer", "where": "Austin", "country": "us"},
                        "id": "call_1",
                    }
                ],
            )
        return AIMessage(content="Done.")

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=fake_fetch_model)
    fake_tool_result = {
        "ok": True,
        "error": "",
        "postings": [
            {"id": "10", "title": "Software Engineer", "company": "TechCo", "location": "Austin"},
        ],
        "total_available": 1,
        "cached": False,
    }

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.fetch_adzuna_jobs", return_value=fake_tool_result),
        patch(
            "scout.nodes.analyse.invoke_structured_with_fallback",
            side_effect=_mock_structured_phase2,
        ),
        patch(
            "scout.nodes.brief.invoke_structured_with_fallback",
            side_effect=_mock_structured_phase2,
        ),
        patch("scout.routing.get_settings", return_value=Settings(min_postings=1)),
    ):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "ambig-1"}}
        paused = graph.invoke({"raw_request": "Engineer, Texas"}, cfg)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["questions"] == [
            "Which type of engineer?",
            "Whole state or a specific city?",
        ]

        resumed = graph.invoke(Command(resume=["Software Engineer", "Austin"]), cfg)

    assert "__interrupt__" not in resumed
    assert resumed["clarify_rounds"] == 1
    assert resumed["role"] == "Software Engineer"
    assert len(resumed["postings"]) == 1


def test_graph_vague_answers_stop_after_two_rounds(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(
                is_clear=False,
                role="Engineer",
                location="Texas",
                country="us",
                questions=["Which type of engineer?"],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Engineer"],
                location="Texas",
                country="us",
                max_days_old=30,
                target_postings=50,
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=lambda messages: AIMessage(content="Done."))

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch(
            "scout.nodes.brief.invoke_structured_with_fallback",
            side_effect=_mock_structured_phase2,
        ),
    ):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "vague-2"}}

        r1 = graph.invoke({"raw_request": "Engineer, Texas"}, cfg)
        assert "__interrupt__" in r1

        r2 = graph.invoke(Command(resume="anything"), cfg)
        assert "__interrupt__" in r2

        r3 = graph.invoke(Command(resume="still anything"), cfg)

    assert "__interrupt__" not in r3
    assert r3["clarify_rounds"] == 2
    assert any("2 clarification rounds" in a for a in r3["assumptions"])
    assert any("2 clarification rounds" in n for n in r3["run_notes"])

