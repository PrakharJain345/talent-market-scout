"""Build and compile the Talent Market Scout StateGraph."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.nodes.analyse import analyse_batch, merge_analysis
from scout.nodes.brief import render_outputs, write_brief
from scout.nodes.clarify import ask_user, assess_request
from scout.nodes.fetch import clean_postings, fetch_postings, fetch_tool_node
from scout.nodes.intake import intake
from scout.nodes.planning import approve_plan, broaden_search, plan_search
from scout.routing import route_after_assess, route_after_clean, route_after_fetch
from scout.state import AgentState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the end-to-end Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake)
    builder.add_node("assess_request", assess_request)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("fetch_tools", fetch_tool_node)
    builder.add_node("clean_postings", clean_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_analysis", merge_analysis)
    builder.add_node("write_brief", write_brief)
    builder.add_node("render_outputs", render_outputs)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_after_assess,
        {"plan_search": "plan_search", "ask_user": "ask_user"},
    )
    builder.add_edge("ask_user", "assess_request")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"fetch_tools": "fetch_tools", "clean_postings": "clean_postings"},
    )
    builder.add_edge("fetch_tools", "fetch_postings")
    builder.add_conditional_edges(
        "clean_postings",
        route_after_clean,
        ["broaden_search", "analyse_batch", "merge_analysis"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", "render_outputs")
    builder.add_edge("render_outputs", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)
