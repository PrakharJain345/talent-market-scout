"""Streamlit UI for the Talent Market Scout Agent with HITL pause/resume."""

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Bridge Streamlit Community Cloud Secrets into os.environ for pydantic-settings and SDKs.
try:
    for _key, _val in st.secrets.items():
        if isinstance(_val, (str, int, float, bool)) and str(_val).strip():
            os.environ[_key] = str(_val)
except (FileNotFoundError, KeyError, RuntimeError):
    pass

from scout.graph import build_graph


@st.cache_resource
def get_compiled_graph():
    """Create the compiled StateGraph and MemorySaver once per server process."""
    checkpointer = MemorySaver()
    return build_graph(checkpointer=checkpointer)


st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout Agent")
st.caption("Evidence-backed hiring market brief powered by LangGraph, Gemini, and Adzuna.")

if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
    st.error(
        "Missing `GOOGLE_API_KEY` in environment or Streamlit Cloud Secrets. "
        "Add `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in "
        "Manage app -> Settings -> Secrets, then reboot the app."
    )
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "graph_result" not in st.session_state:
    st.session_state.graph_result = None

graph = get_compiled_graph()

with st.form("request_form"):
    raw_request = st.text_input(
        "Hiring request (role + location, optional seniority/remote/currency)",
        placeholder="e.g. Data Analyst, Bangalore  or  Engineer, Texas",
    )
    submitted = st.form_submit_button("Run Scout")

if submitted and raw_request.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner("Running Talent Market Scout..."):
        st.session_state.graph_result = graph.invoke(
            {"raw_request": raw_request.strip()}, config
        )

result = st.session_state.graph_result

if result and result.get("__interrupt__"):
    interrupt_item = result["__interrupt__"][0]
    payload = interrupt_item.value if hasattr(interrupt_item, "value") else interrupt_item
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    if isinstance(payload, dict) and payload.get("type") == "approve_plan":
        plan = payload.get("plan") or {}
        st.subheader("Approve or Edit Search Plan")
        with st.form("approve_plan_form"):
            titles_str = st.text_input(
                "Title variants (comma-separated)",
                value=", ".join(plan.get("title_variants") or []),
            )
            location_str = st.text_input("Location", value=plan.get("location") or "")
            country_str = st.text_input("Country code", value=plan.get("country") or "")
            days_val = st.number_input(
                "Max days old", min_value=1, max_value=365, value=int(plan.get("max_days_old") or 30)
            )
            target_val = st.number_input(
                "Target postings",
                min_value=10,
                max_value=500,
                value=int(plan.get("target_postings") or 100),
            )
            approved = st.form_submit_button("Approve & Fetch Postings")

        if approved:
            resume_payload = {
                "approved": True,
                "title_variants": [t.strip() for t in titles_str.split(",") if t.strip()],
                "location": location_str.strip(),
                "country": country_str.strip().lower(),
                "max_days_old": int(days_val),
                "target_postings": int(target_val),
            }
            with st.spinner("Fetching and analysing postings..."):
                st.session_state.graph_result = graph.invoke(
                    Command(resume=resume_payload), config
                )
            st.rerun()
    else:
        questions = payload.get("questions", []) if isinstance(payload, dict) else [str(payload)]
        st.subheader("Clarifying Questions")
        with st.form("clarify_form"):
            answers = [
                st.text_input(q, key=f"clarify_q_{idx}")
                for idx, q in enumerate(questions)
            ]
            answered = st.form_submit_button("Submit Answers")

        if answered:
            clean_answers = [a.strip() for a in answers if a.strip()] or ["anything"]
            with st.spinner("Resuming run..."):
                st.session_state.graph_result = graph.invoke(
                    Command(resume=clean_answers), config
                )
            st.rerun()

elif result and result.get("brief_markdown"):
    st.markdown(result["brief_markdown"])
    brief = result.get("brief")
    if brief is not None:
        st.download_button(
            "Download Brief JSON",
            data=brief.model_dump_json(indent=2),
            file_name="market_brief.json",
            mime="application/json",
        )
