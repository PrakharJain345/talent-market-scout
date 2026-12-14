"""Deterministic market statistics computed in pure Python (no LLM, no network)."""

from collections import Counter
from datetime import UTC, datetime
from typing import Literal

from scout.schemas import (
    BatchResult,
    EmployerCount,
    MarketStats,
    PostingExtraction,
    SkillCount,
)

# Canonical alias map applied after LLM extraction to merge common spelling variants.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "py": "Python",
    "python": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "bi": "BI",
    "reactjs": "React",
    "react.js": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
}

# Per-currency (hourly_max, monthly_max, annual_min, annual_max) sanity bounds.
_SALARY_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "INR": (2_000.0, 150_000.0, 150_000.0, 20_000_000.0),
    "DEFAULT": (200.0, 15_000.0, 15_000.0, 1_000_000.0),
}


def normalize_skill(raw: str) -> str:
    """Normalize a skill name using SKILL_ALIASES while preserving clean casing."""
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return ""
    alias = SKILL_ALIASES.get(cleaned.lower())
    return alias if alias else cleaned


def count_skills(
    extractions: list[PostingExtraction],
    denominator: int,
    limit: int = 10,
) -> list[SkillCount]:
    """Count each skill at most once per posting and return top N with shares."""
    counts: Counter[str] = Counter()
    for item in extractions:
        unique_for_posting = {
            norm for raw in item.skills if (norm := normalize_skill(raw))
        }
        counts.update(unique_for_posting)

    if denominator <= 0:
        return []

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [
        SkillCount(
            skill=skill,
            count=count,
            pct=round((count / denominator) * 100.0, 1),
        )
        for skill, count in ranked
    ]


def normalize_annual_salary(
    posting: dict,
    currency: str,
) -> tuple[float | None, bool]:
    """Normalize one posting's non-predicted salary to annual pay.

    Returns (annual_salary, was_excluded). Predicted or missing salaries return (None, False).
    Values outside annual sanity bounds return (None, True).
    """
    raw_predicted = posting.get("salary_is_predicted")
    try:
        is_predicted = bool(int(raw_predicted)) if raw_predicted is not None else False
    except (TypeError, ValueError):
        is_predicted = bool(raw_predicted)

    if is_predicted:
        return None, False

    smin = posting.get("salary_min")
    smax = posting.get("salary_max")
    nums: list[float] = []
    for val in (smin, smax):
        if isinstance(val, (int, float)) and val > 0:
            nums.append(float(val))
    if not nums:
        return None, False

    midpoint = sum(nums) / len(nums)
    hourly_max, monthly_max, annual_min, annual_max = _SALARY_BOUNDS.get(
        currency.upper(), _SALARY_BOUNDS["DEFAULT"]
    )

    if midpoint <= hourly_max:
        annual = midpoint * 2080.0  # 40 hrs/week * 52 weeks
    elif midpoint <= monthly_max:
        annual = midpoint * 12.0
    else:
        annual = midpoint

    if annual_min <= annual <= annual_max:
        return round(annual, 2), False
    return None, True


def percentile(sorted_vals: list[float], p: float) -> float:
    """Compute linear-interpolated percentile (0.0 to 1.0) on a sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (len(sorted_vals) - 1) * p
    low = int(idx)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = idx - low
    val = sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac
    return round(val, 2)


def count_top_employers(postings: list[dict], limit: int = 5) -> list[EmployerCount]:
    """Return top N hiring employers by posting count after deduplication."""
    counts: Counter[str] = Counter()
    for p in postings:
        company = str(p.get("company") or "").strip()
        if company:
            counts[company] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [EmployerCount(employer=name, count=cnt) for name, cnt in ranked]


def compute_recency_shares(
    postings: list[dict],
    now: datetime | None = None,
) -> tuple[float, float, float]:
    """Return (% in last 7 days, % in last 14 days, % in last 30 days)."""
    total = len(postings)
    if total == 0:
        return 0.0, 0.0, 0.0

    ref = now or datetime.now(UTC)
    c7 = c14 = c30 = 0
    for p in postings:
        raw_dt = str(p.get("created") or "").strip()
        if not raw_dt:
            continue
        try:
            dt = datetime.fromisoformat(raw_dt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
        except ValueError:
            continue
        age_days = (ref - dt).total_seconds() / 86400.0
        if age_days <= 7.0:
            c7 += 1
        if age_days <= 14.0:
            c14 += 1
        if age_days <= 30.0:
            c30 += 1

    return (
        round((c7 / total) * 100.0, 1),
        round((c14 / total) * 100.0, 1),
        round((c30 / total) * 100.0, 1),
    )


def compute_confidence(
    n: int,
    consistent: bool = True,
) -> Literal["High", "Medium", "Low"]:
    """Assign High / Medium / Low confidence strictly from sample size and signal consistency."""
    if n >= 30 and consistent:
        return "High"
    if n >= 10:
        return "Medium"
    return "Low"


def compute_hiring_outlook(
    stats: MarketStats,
) -> Literal["Favourable", "Competitive", "Hard to fill"]:
    """Compute a demand-side hiring outlook proxy from volume, concentration, recency, and pay."""
    if stats.relevant_count == 0:
        return "Competitive"

    score = 0
    if stats.relevant_count >= 60:
        score += 1
    if stats.posted_last_7_days_pct >= 40.0:
        score += 1
    if stats.top_employers:
        top_share = stats.top_employers[0].count / stats.relevant_count
        # Many employers competing (low concentration) signals higher competition.
        if top_share <= 0.20:
            score += 1
    if stats.salary_disclosure_pct < 25.0:
        score += 1
    if stats.salary_p25 > 0 and (stats.salary_p75 / stats.salary_p25) > 1.8:
        score += 1

    if score <= 1:
        return "Favourable"
    if score <= 3:
        return "Competitive"
    return "Hard to fill"


def compute_market_stats(
    postings: list[dict],
    batch_results: list[BatchResult],
    *,
    total_fetched: int,
    currency: str,
    min_postings: int = 15,
    now: datetime | None = None,
) -> MarketStats:
    """Aggregate batch extractions and raw posting fields into deterministic MarketStats."""
    extractions_by_id: dict[str, PostingExtraction] = {}
    for batch in batch_results:
        for ext in batch.extractions:
            extractions_by_id[str(ext.posting_id)] = ext

    # Filter out postings the LLM marked irrelevant; keep un-extracted postings if a batch failed.
    relevant_postings: list[dict] = []
    relevant_extractions: list[PostingExtraction] = []
    for p in postings:
        pid = str(p.get("id") or "")
        ext = extractions_by_id.get(pid)
        if ext is None:
            relevant_postings.append(p)
        elif ext.is_relevant:
            relevant_postings.append(p)
            relevant_extractions.append(ext)

    relevant_count = len(relevant_postings)
    salaries: list[float] = []
    excluded_count = 0
    for p in relevant_postings:
        effective_currency = str(p.get("currency") or currency or "USD")
        annual, excluded = normalize_annual_salary(p, effective_currency)
        if excluded:
            excluded_count += 1
        elif annual is not None:
            salaries.append(annual)

    salaries.sort()
    disclosed_count = len(salaries)
    disclosure_pct = (
        round((disclosed_count / relevant_count) * 100.0, 1)
        if relevant_count > 0
        else 0.0
    )

    p7, p14, p30 = compute_recency_shares(relevant_postings, now=now)
    top_employers = count_top_employers(relevant_postings)
    top_skills = count_skills(relevant_extractions, denominator=relevant_count)

    stats = MarketStats(
        total_fetched=total_fetched,
        relevant_count=relevant_count,
        posted_last_7_days_pct=p7,
        posted_last_14_days_pct=p14,
        posted_last_30_days_pct=p30,
        top_employers=top_employers,
        salary_disclosed_count=disclosed_count,
        salary_disclosure_pct=disclosure_pct,
        salary_excluded_count=excluded_count,
        salary_currency=currency or (relevant_postings[0].get("currency", "") if relevant_postings else ""),
        salary_median=percentile(salaries, 0.50),
        salary_p25=percentile(salaries, 0.25),
        salary_p75=percentile(salaries, 0.75),
        top_skills=top_skills,
        thin_data=relevant_count < min_postings,
    )
    stats.suggested_outlook = compute_hiring_outlook(stats)
    return stats
