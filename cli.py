"""Terminal runner for the Talent Market Scout Agent (Phase 1)."""

import argparse
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

# Allow running `python cli.py "..."` directly from the repo root without `pip install -e .`.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scout.graph import build_graph


def _prompt_for_answers(questions: list[str]) -> list[str]:
    """Print clarifying questions and collect answers from stdin."""
    print("\nNeed a bit more detail before searching:")
    answers: list[str] = []
    for idx, question in enumerate(questions, start=1):
        print(f"  {idx}. {question}")
        answer = input(f"  Answer {idx}: ").strip()
        if answer:
            answers.append(answer)
    if not answers:
        answers.append("anything")
    return answers


def _prompt_for_plan_approval(plan: dict) -> dict:
    """Print the proposed SearchPlan and let the user approve or edit it."""
    print("\nProposed search plan:")
    print(f"  Title variants : {plan.get('title_variants')}")
    print(f"  Location       : {plan.get('location') or '(country-wide)'}")
    print(f"  Country        : {plan.get('country')}")
    print(f"  Max days old   : {plan.get('max_days_old')}")
    print(f"  Target postings: {plan.get('target_postings')}")

    choice = input("Press Enter to approve, or type 'e' to edit: ").strip().lower()
    if choice != "e":
        return {"approved": True}

    titles_raw = input("  Title variants (comma-separated, blank to keep): ").strip()
    location_raw = input("  Location (blank to keep): ").strip()
    days_raw = input("  Max days old (blank to keep): ").strip()

    edits: dict = {"approved": True}
    if titles_raw:
        edits["title_variants"] = [t.strip() for t in titles_raw.split(",") if t.strip()]
    if location_raw:
        edits["location"] = location_raw
    if days_raw.isdigit():
        edits["max_days_old"] = int(days_raw)
    return edits


def run_cli(request: str) -> None:
    """Invoke the Scout graph with a thread_id, handling any interrupt/resume cycle."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"raw_request": request}, config)

    while result.get("__interrupt__"):
        interrupt_item = result["__interrupt__"][0]
        payload = interrupt_item.value if hasattr(interrupt_item, "value") else interrupt_item
        if isinstance(payload, dict) and payload.get("type") == "approve_plan":
            resume_val = _prompt_for_plan_approval(payload.get("plan") or {})
        else:
            questions = payload.get("questions", []) if isinstance(payload, dict) else [str(payload)]
            resume_val = _prompt_for_answers(questions)
        result = graph.invoke(Command(resume=resume_val), config)

    raw_postings = result.get("raw_postings") or []
    postings = result.get("postings") or []
    errors = result.get("fetch_errors") or []
    assumptions = result.get("assumptions") or []

    print("\n=== Phase 1 Run Summary ===")
    print(f"Role: {result.get('role') or '(unset)'}")
    print(f"Location: {result.get('location') or '(country-wide)'} ({result.get('country')})")
    print(f"Raw postings fetched: {len(raw_postings)}")
    print(f"Cleaned relevant postings: {len(postings)}")

    if postings:
        print("\nSample postings:")
        for p in postings[:5]:
            print(f"  - {p.get('title')} | {p.get('company')} | {p.get('location')}")

    if assumptions:
        print("\nAssumptions:")
        for item in assumptions:
            print(f"  - {item}")

    if errors:
        print("\nFetch errors:")
        for err in errors:
            print(f"  - {err}")

    if result.get("brief_markdown"):
        print("\n" + result["brief_markdown"])

    print("\nRun notes:")
    for note in result.get("run_notes") or []:
        print(f"  - {note}")


def main() -> None:
    """Parse CLI arguments and run the agent."""
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    args = parser.parse_args()
    run_cli(args.request)


if __name__ == "__main__":
    main()
