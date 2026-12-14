"""Brief writing and rendering nodes: structured MarketBrief + JSON/Markdown output."""

import json
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from scout.llm import StructuredOutputError, invoke_structured_with_fallback
from scout.prompts import WRITE_BRIEF_PROMPT
from scout.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendation,
    RunNotes,
)
from scout.state import AgentState
from scout.stats import compute_confidence


def _build_run_notes(state: AgentState, stats: MarketStats) -> RunNotes:
    """Assemble deterministic RunNotes from state and batch errors."""
    batch_errors: list[str] = []
    for br in state.get("batch_results") or []:
        batch_errors.extend(br.errors)

    all_errors = list(state.get("fetch_errors") or []) + batch_errors
    return RunNotes(
        questions_asked=list(state.get("asked_questions") or state.get("clarify_questions") or []),
        answers_given=list(state.get("clarify_answers") or []),
        postings_fetched=stats.total_fetched,
        postings_analysed=stats.relevant_count,
        retries_used=int(state.get("retries") or 0),
        assumptions=list(state.get("assumptions") or []),
        errors=all_errors,
    )


def _fallback_brief(
    role: str,
    location: str,
    stats: MarketStats,
    run_notes: RunNotes,
) -> MarketBrief:
    """Deterministic fallback brief if LLM structured output fails after retries."""
    loc_label = location or "the target region"
    if stats.relevant_count == 0:
        summary = (
            f"No usable postings were found for {role or 'the requested role'} in {loc_label}. "
            "See run notes for search parameters and any API errors."
        )
        reason = "No usable postings found (demand-side evidence unavailable)."
    else:
        summary = (
            f"Analysed {stats.relevant_count} relevant postings for {role or 'the requested role'} "
            f"in {loc_label}. Pay is disclosed in {stats.salary_disclosure_pct}% of postings."
        )
        reason = "Demand-side proxy computed from posting volume, recency, and pay disclosure."

    insights = [
        Insight(
            statement=f"{stats.relevant_count} relevant postings matched the search criteria.",
            confidence=compute_confidence(stats.relevant_count),
            postings_count=stats.relevant_count,
        )
    ]
    top_skills = [s.skill for s in stats.top_skills[:5]]
    band = (
        f"{stats.salary_currency} {stats.salary_p25:,.0f} to {stats.salary_p75:,.0f} per year"
        if stats.salary_disclosed_count > 0
        else "Not enough disclosed salary data"
    )
    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendation(
            suggested_title=role or "Target Role",
            salary_band=band,
            top_skills=top_skills,
        ),
        hiring_outlook=HiringOutlook(rating=stats.suggested_outlook, reason=reason),
        run_notes=run_notes,
    )


def write_brief(state: AgentState) -> dict:
    """Generate structured MarketBrief around deterministic MarketStats."""
    stats: MarketStats = state.get("stats") or MarketStats()
    role = (state.get("role") or state.get("raw_request") or "").strip()
    location = (state.get("location") or "").strip()
    run_notes_obj = _build_run_notes(state, stats)

    salary_consistent = (
        (stats.salary_p75 / stats.salary_p25) <= 2.5 if stats.salary_p25 > 0 else True
    )
    confidence_guide = {
        "volume_confidence": compute_confidence(stats.relevant_count),
        "salary_confidence": compute_confidence(
            stats.salary_disclosed_count, consistent=salary_consistent
        ),
        "skills_confidence": compute_confidence(stats.relevant_count),
    }

    prompt_payload = {
        "role": role,
        "location": location or "country-wide",
        "stats": stats.model_dump(),
        "confidence_guide": confidence_guide,
        "run_notes": run_notes_obj.model_dump(),
    }

    try:
        brief: MarketBrief = invoke_structured_with_fallback(
            MarketBrief,
            [
                SystemMessage(content=WRITE_BRIEF_PROMPT),
                HumanMessage(content=json.dumps(prompt_payload, ensure_ascii=False)),
            ],
            use_brief_model=True,
        )
        # Keep deterministic run_notes, confidence tags, and outlook rating owned by Python.
        brief.run_notes = run_notes_obj
        brief.hiring_outlook.rating = stats.suggested_outlook
        for ins in brief.insights:
            ins.confidence = compute_confidence(ins.postings_count)
    except StructuredOutputError as exc:
        run_notes_obj.errors.append(f"Brief LLM fallback used: {exc}")
        brief = _fallback_brief(role, location, stats, run_notes_obj)

    return {
        "brief": brief,
        "run_notes": ["Market brief generated."],
    }


def _slugify(text: str) -> str:
    """Create a filesystem-safe folder name for saved brief outputs."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:60] or "market_brief"


def format_brief_markdown(
    brief: MarketBrief,
    stats: MarketStats,
    role: str,
    location: str,
) -> str:
    """Render MarketBrief + MarketStats into the PRD section 10.2 Markdown layout."""
    cur = stats.salary_currency or "N/A"
    pay_line = (
        f"{cur} {stats.salary_median:,.0f} median "
        f"(25th-75th: {cur} {stats.salary_p25:,.0f} to {cur} {stats.salary_p75:,.0f})"
        if stats.salary_disclosed_count > 0
        else "Insufficient disclosed salary data"
    )
    employers_line = (
        ", ".join(f"{e.employer} ({e.count})" for e in stats.top_employers) or "None"
    )
    skills_line = ", ".join(brief.recommendations.top_skills) or "None extracted"

    lines = [
        f"# Talent Market Brief: {role or 'Target Role'} ({location or 'Country-wide'})",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Key numbers",
        f"- **Relevant postings:** {stats.relevant_count} (out of {stats.total_fetched} fetched)",
        (
            f"- **Recency:** {stats.posted_last_7_days_pct}% in last 7d | "
            f"{stats.posted_last_14_days_pct}% in 14d | {stats.posted_last_30_days_pct}% in 30d"
        ),
        f"- **Pay:** {pay_line}",
        (
            f"- **Pay disclosure rate:** {stats.salary_disclosure_pct}% "
            f"({stats.salary_disclosed_count} postings; {stats.salary_excluded_count} excluded)"
        ),
        f"- **Top employers:** {employers_line}",
        "",
        "## Insights",
    ]
    for ins in brief.insights:
        lines.append(
            f"- {ins.statement} **Confidence: {ins.confidence}** (n={ins.postings_count})"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested title:** {brief.recommendations.suggested_title}",
            f"- **Salary band:** {brief.recommendations.salary_band}",
            f"- **Lead skills:** {skills_line}",
            "",
            "## Hiring outlook",
            f"- **Rating:** {brief.hiring_outlook.rating}",
            f"- **Reason:** {brief.hiring_outlook.reason}",
            "",
            "## Run notes",
            (
                f"- **Postings fetched / analysed:** {brief.run_notes.postings_fetched} / "
                f"{brief.run_notes.postings_analysed}"
            ),
            f"- **Broadening retries used:** {brief.run_notes.retries_used}",
            f"- **Questions asked:** {brief.run_notes.questions_asked or 'None'}",
            f"- **Answers given:** {brief.run_notes.answers_given or 'None'}",
            f"- **Assumptions:** {brief.run_notes.assumptions or 'None'}",
            f"- **Errors:** {brief.run_notes.errors or 'None'}",
        ]
    )
    return "\n".join(lines)


def render_outputs(state: AgentState) -> dict:
    """Format Markdown and save brief.json + brief.md under outputs/."""
    brief: MarketBrief = state["brief"]
    stats: MarketStats = state.get("stats") or MarketStats()
    role = (state.get("role") or state.get("raw_request") or "").strip()
    location = (state.get("location") or "").strip()

    markdown = format_brief_markdown(brief, stats, role, location)

    out_dir = Path("outputs") / _slugify(f"{role}_{location}")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "brief.json"
    md_path = out_dir / "brief.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    return {
        "brief_markdown": markdown,
        "run_notes": [f"Saved brief outputs to {json_path} and {md_path}."],
    }
