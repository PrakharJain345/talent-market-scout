"""Analysis node: per-batch structured extraction via Send API."""

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import get_settings
from scout.llm import StructuredOutputError, invoke_structured_with_fallback
from scout.prompts import ANALYSE_BATCH_PROMPT
from scout.schemas import BatchExtraction, BatchResult
from scout.state import AgentState
from scout.stats import compute_market_stats


def _format_batch_for_llm(batch: list[dict], role: str) -> str:
    """Format only trimmed posting fields (title, company, location, snippet) for the LLM."""
    lines = [f"Target role: {role or 'unspecified'}", f"Postings in batch: {len(batch)}", ""]
    for idx, p in enumerate(batch, start=1):
        pid = str(p.get("id") or f"idx_{idx}")
        title = str(p.get("title") or "").strip()
        company = str(p.get("company") or "").strip()
        location = str(p.get("location") or "").strip()
        snippet = str(p.get("description") or "").strip().replace("\n", " ")[:400]
        lines.append(
            f"[{idx}] posting_id={pid} | title={title} | company={company} | "
            f"location={location}\n    snippet={snippet}"
        )
    return "\n".join(lines)


def analyse_batch(state: dict) -> dict:
    """Extract skills, seniority, relevance, and remote flag for one batch of postings."""
    batch: list[dict] = state.get("batch") or []
    role: str = state.get("role") or ""
    batch_index: int = int(state.get("batch_index") or 0)

    if not batch:
        return {"batch_results": [BatchResult(extractions=[], errors=[])]}

    prompt_text = _format_batch_for_llm(batch, role)
    try:
        parsed: BatchExtraction = invoke_structured_with_fallback(
            BatchExtraction,
            [
                SystemMessage(content=ANALYSE_BATCH_PROMPT),
                HumanMessage(content=prompt_text),
            ],
            use_brief_model=False,
        )
        return {
            "batch_results": [BatchResult(extractions=parsed.extractions, errors=[])],
            "run_notes": [
                f"Analysed batch {batch_index + 1} ({len(parsed.extractions)}/{len(batch)} postings)."
            ],
        }
    except (StructuredOutputError, RuntimeError, ValueError) as exc:
        err = f"Batch {batch_index + 1} failed: {exc}"
        return {
            "batch_results": [BatchResult(extractions=[], errors=[err])],
            "run_notes": [err],
        }


def merge_analysis(state: AgentState) -> dict:
    """Merge batch extractions and compute all deterministic numbers in Python."""
    settings = get_settings()
    postings = state.get("postings") or []
    batch_results = state.get("batch_results") or []
    raw_postings = state.get("raw_postings") or []
    currency = state.get("currency") or ""

    stats = compute_market_stats(
        postings,
        batch_results,
        total_fetched=len(raw_postings),
        currency=currency,
        min_postings=settings.min_postings,
    )

    note = (
        f"Merged analysis: {stats.relevant_count} relevant postings, "
        f"{stats.salary_disclosed_count} with disclosed pay ({stats.salary_disclosure_pct}%), "
        f"outlook proxy={stats.suggested_outlook}."
    )
    return {
        "stats": stats,
        "run_notes": [note],
    }
