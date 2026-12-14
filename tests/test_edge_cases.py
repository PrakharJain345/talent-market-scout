"""Phase 3 edge-case tests with mocked API and fake LLM (must never crash)."""

import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import respx
from langchain_core.messages import AIMessage
from langgraph.types import Command

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scout.config import Settings
from scout.graph import build_graph
from scout.llm import StructuredOutputError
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


def _default_brief(postings_fetched: int = 0, postings_analysed: int = 0) -> MarketBrief:
    return MarketBrief(
        summary="Summary based on available postings.",
        insights=[Insight(statement="Sample insight.", confidence="Low", postings_count=postings_analysed)],
        recommendations=Recommendation(
            suggested_title="Data Analyst",
            salary_band="Not enough disclosed salary data",
            top_skills=["SQL"],
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="Demand-side proxy."),
        run_notes=RunNotes(
            questions_asked=[],
            answers_given=[],
            postings_fetched=postings_fetched,
            postings_analysed=postings_analysed,
            retries_used=0,
            assumptions=[],
            errors=[],
        ),
    )


def test_edge_zero_postings_no_crash(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(min_postings=15, max_retries=2, cache_dir=tmp_path)

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, role="Niche Role", location="SmallTown", country="in")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Niche Role"], location="SmallTown", country="in")
        raise AssertionError(schema)

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=lambda msgs: AIMessage(content="No results."))
    empty_tool = {"ok": True, "error": "", "postings": [], "total_available": 0, "cached": False}

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.fetch_adzuna_jobs", return_value=empty_tool),
        patch("scout.nodes.brief.invoke_structured_with_fallback", return_value=_default_brief()),
        patch("scout.routing.get_settings", return_value=settings),
        patch("scout.nodes.fetch.get_settings", return_value=settings),
        patch("scout.nodes.planning.get_settings", return_value=settings),
    ):
        out = build_graph().invoke(
            {"raw_request": "Niche Role, SmallTown"},
            {"configurable": {"thread_id": "edge-zero"}},
        )

    assert out["retries"] == 2
    assert out["stats"].relevant_count == 0
    assert out["stats"].thin_data is True
    assert any("Thin data" in n for n in out["run_notes"])
    assert (tmp_path / "outputs").exists()


def test_edge_300_plus_postings_send_fanout(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    postings_320 = [
        {
            "id": str(i),
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Bangalore",
            "description": "Requires SQL and Python.",
            "salary_is_predicted": 0,
            "country": "in",
            "currency": "INR",
        }
        for i in range(320)
    ]

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, role="Data Analyst", location="Bangalore", country="in")
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst"],
                location="Bangalore",
                country="in",
                target_postings=320,
            )
        raise AssertionError(schema)

    turns = {"n": 0}

    def fake_fetch_model(msgs):
        turns["n"] += 1
        if turns["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                        "id": "call_320",
                    }
                ],
            )
        return AIMessage(content="Fetched 320 postings.")

    def fake_phase2(schema, payload, *, use_brief_model=False):
        if schema is BatchExtraction:
            # Parse posting_id lines from prompt text so each batch returns all 50 (or 20) IDs.
            text = payload[1].content
            ids = []
            for line in text.splitlines():
                if "posting_id=" in line:
                    pid = line.split("posting_id=", 1)[1].split(" |", 1)[0].strip()
                    ids.append(pid)
            return BatchExtraction(
                extractions=[
                    PostingExtraction(posting_id=pid, is_relevant=True, skills=["SQL", "Python"])
                    for pid in ids
                ]
            )
        if schema is MarketBrief:
            return _default_brief(320, 320)
        raise AssertionError(schema)

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=fake_fetch_model)
    tool_res = {"ok": True, "error": "", "postings": postings_320, "total_available": 320, "cached": False}

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.fetch_adzuna_jobs", return_value=tool_res),
        patch("scout.nodes.analyse.invoke_structured_with_fallback", side_effect=fake_phase2),
        patch("scout.nodes.brief.invoke_structured_with_fallback", side_effect=fake_phase2),
    ):
        out = build_graph().invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            {"configurable": {"thread_id": "edge-320"}},
        )

    assert len(out["batch_results"]) == 7  # 320 / 50 = 6*50 + 1*20
    assert out["stats"].relevant_count == 320


def test_edge_api_429_recorded_in_run_notes_no_crash(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(
        adzuna_app_id="id",
        adzuna_app_key="key",
        min_postings=15,
        max_retries=1,
        cache_dir=tmp_path,
    )

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, role="Data Analyst", location="Bangalore", country="in")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country="in")
        raise AssertionError(schema)

    turns = {"n": 0}

    def fake_fetch(msgs):
        turns["n"] += 1
        if turns["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                        "id": "c1",
                    }
                ],
            )
        return AIMessage(content="Stopping after 429 error.")

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=fake_fetch)

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.get_settings", return_value=settings),
        patch("scout.routing.get_settings", return_value=settings),
        patch("scout.nodes.fetch.get_settings", return_value=settings),
        patch("scout.nodes.planning.get_settings", return_value=settings),
        patch("tenacity.nap.time.sleep", return_value=None),
        patch("scout.nodes.brief.invoke_structured_with_fallback", return_value=_default_brief()),
        respx.mock() as router,
    ):
        router.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            return_value=httpx.Response(429)
        )
        out = build_graph().invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            {"configurable": {"thread_id": "edge-429"}},
        )

    assert any("429" in err for err in out["brief"].run_notes.errors)


def test_edge_malformed_llm_output_fails_only_bad_batch_and_brief_falls_back(
    tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    settings = Settings(min_postings=1, batch_size=2, cache_dir=tmp_path)
    postings_3 = [
        {"id": "1", "title": "Data Analyst", "company": "A", "location": "BLR", "description": "SQL"},
        {"id": "2", "title": "Data Analyst", "company": "B", "location": "BLR", "description": "SQL"},
        {"id": "3", "title": "Data Analyst", "company": "C", "location": "BLR", "description": "Python"},
    ]

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, role="Data Analyst", location="Bangalore", country="in")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country="in")
        raise AssertionError(schema)

    turns = {"n": 0}

    def fake_fetch(msgs):
        turns["n"] += 1
        if turns["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                        "id": "c1",
                    }
                ],
            )
        return AIMessage(content="Done.")

    batch_calls = {"n": 0}

    def flaky_batch(schema, payload, *, use_brief_model=False):
        batch_calls["n"] += 1
        if batch_calls["n"] == 1:
            raise StructuredOutputError("Malformed JSON in batch 1")
        return BatchExtraction(
            extractions=[PostingExtraction(posting_id="3", is_relevant=True, skills=["Python"])]
        )

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=fake_fetch)
    tool_res = {"ok": True, "error": "", "postings": postings_3, "total_available": 3, "cached": False}

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.tools.jobs.fetch_adzuna_jobs", return_value=tool_res),
        patch("scout.nodes.analyse.invoke_structured_with_fallback", side_effect=flaky_batch),
        patch(
            "scout.nodes.brief.invoke_structured_with_fallback",
            side_effect=StructuredOutputError("Malformed brief JSON"),
        ),
        patch("scout.routing.get_settings", return_value=settings),
        patch("scout.nodes.fetch.get_settings", return_value=settings),
        patch("scout.nodes.analyse.get_settings", return_value=settings),
    ):
        out = build_graph().invoke(
            {"raw_request": "Data Analyst, Bangalore"},
            {"configurable": {"thread_id": "edge-malformed"}},
        )

    # Batch 1 failed, Batch 2 succeeded, and write_brief used deterministic fallback.
    assert len(out["batch_results"]) == 2
    assert any("Malformed JSON in batch 1" in e for e in out["brief"].run_notes.errors)
    assert any("Brief LLM fallback used" in e for e in out["brief"].run_notes.errors)
    assert out["brief"].summary


def test_edge_vague_answer_twice_proceeds_with_assumption(tmp_path: Path, monkeypatch):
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
            return SearchPlan(title_variants=["Engineer"], location="Texas", country="us")
        raise AssertionError(schema)

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=lambda msgs: AIMessage(content="Done."))

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.nodes.brief.invoke_structured_with_fallback", return_value=_default_brief()),
    ):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "edge-vague"}}
        p1 = graph.invoke({"raw_request": "Engineer, Texas"}, cfg)
        assert "__interrupt__" in p1
        p2 = graph.invoke(Command(resume="anything"), cfg)
        assert "__interrupt__" in p2
        done = graph.invoke(Command(resume="any"), cfg)

    assert "__interrupt__" not in done
    assert done["clarify_rounds"] == 2
    assert done["brief"].run_notes.assumptions


def test_approve_plan_pause_and_edit(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(enable_plan_approval=True, min_postings=15, max_retries=0, cache_dir=tmp_path)

    def fake_structured(schema, payload):
        if schema is ClarityCheck:
            return ClarityCheck(is_clear=True, role="Data Analyst", location="Bangalore", country="in")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country="in")
        raise AssertionError(schema)

    fake_fast = _FakeModel(structured_fn=fake_structured)
    fake_brief = _FakeModel(tool_fn=lambda msgs: AIMessage(content="Done."))

    with (
        patch("scout.nodes.clarify.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_fast_model", return_value=fake_fast),
        patch("scout.nodes.planning.get_settings", return_value=settings),
        patch("scout.nodes.fetch.get_brief_model", return_value=fake_brief),
        patch("scout.routing.get_settings", return_value=settings),
        patch("scout.nodes.fetch.get_settings", return_value=settings),
        patch("scout.nodes.brief.invoke_structured_with_fallback", return_value=_default_brief()),
    ):
        graph = build_graph()
        cfg = {"configurable": {"thread_id": "plan-edit-1"}}
        paused = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["type"] == "approve_plan"

        resumed = graph.invoke(
            Command(resume={"approved": True, "title_variants": ["BI Analyst"], "max_days_old": 45}),
            cfg,
        )

    assert "__interrupt__" not in resumed
    assert resumed["plan_approved"] is True
    assert resumed["search_plan"].title_variants == ["BI Analyst"]
    assert resumed["search_plan"].max_days_old == 45

