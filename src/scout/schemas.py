"""Pydantic v2 models for structured LLM output and computed market stats.

Models are intentionally flat and avoid complex Union types so structured
output stays reliable across providers, including the Gemini free tier.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """Result of checking whether the user's hiring request is clear enough."""

    is_clear: bool = Field(
        description="True if role and location (or remote + country) are clear enough to search."
    )
    role: str = Field(default="", description="Parsed job role/title, or empty if unclear.")
    location: str = Field(default="", description="Parsed city/state/region, or empty if unclear.")
    country: str = Field(
        default="",
        description="2-letter Adzuna country code in lowercase (e.g. 'in', 'us', 'gb'), or empty if unknown.",
    )
    seniority: str = Field(default="", description="Parsed seniority if given (e.g. 'senior'), else empty.")
    work_mode: str = Field(default="", description="'remote', 'onsite', 'hybrid', or empty.")
    currency: str = Field(default="", description="3-letter currency code if given, else empty.")
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 short clarifying questions when is_clear is False; empty when True.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Any explicit assumptions made if proceeding without full details.",
    )


class SearchPlan(BaseModel):
    """Structured search parameters produced before calling the jobs tool."""

    title_variants: list[str] = Field(
        description="1 to 3 concise job title search queries (primary title first)."
    )
    location: str = Field(description="Location string to pass to the jobs search tool.")
    country: str = Field(description="2-letter lowercase Adzuna country code (e.g. 'in', 'us').")
    max_days_old: int = Field(default=30, description="Lookback window in days.")
    target_postings: int = Field(default=100, description="Target number of postings to fetch.")


class PostingExtraction(BaseModel):
    """Per-posting attributes extracted by the LLM for one job posting."""

    posting_id: str
    is_relevant: bool
    skills: list[str] = Field(default_factory=list)
    seniority: str = ""
    remote: bool = False


class BatchExtraction(BaseModel):
    """Structured output wrapper for one batch of postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class BatchResult(BaseModel):
    """Output of one batch of per-posting extractions (merged via reducer)."""

    extractions: list[PostingExtraction] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    """Count and share for one normalised skill."""

    skill: str
    count: int
    pct: float


class EmployerCount(BaseModel):
    """Posting count for one employer."""

    employer: str
    count: int


class MarketStats(BaseModel):
    """Deterministic demand and pay numbers computed in Python."""

    total_fetched: int = 0
    relevant_count: int = 0
    posted_last_7_days_pct: float = 0.0
    posted_last_14_days_pct: float = 0.0
    posted_last_30_days_pct: float = 0.0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary_disclosed_count: int = 0
    salary_disclosure_pct: float = 0.0
    salary_excluded_count: int = 0
    salary_currency: str = ""
    salary_median: float = 0.0
    salary_p25: float = 0.0
    salary_p75: float = 0.0
    top_skills: list[SkillCount] = Field(default_factory=list)
    suggested_outlook: Literal["Favourable", "Competitive", "Hard to fill"] = "Competitive"
    thin_data: bool = False


class Insight(BaseModel):
    """One evidence-backed takeaway with code-computed confidence."""

    statement: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int


class Recommendation(BaseModel):
    """Actionable hiring guidance derived from the stats."""

    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    """Overall demand-side hiring difficulty rating."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    """Audit trail of clarifications, counts, retries, and errors."""

    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    retries_used: int
    assumptions: list[str]
    errors: list[str]


class MarketBrief(BaseModel):
    """Final structured brief produced at the end of a run."""

    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
