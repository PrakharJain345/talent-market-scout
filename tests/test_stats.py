"""Pure-Python unit tests for stats.py (no LLM, no network)."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scout.schemas import BatchResult, EmployerCount, MarketStats, PostingExtraction
from scout.stats import (
    compute_confidence,
    compute_hiring_outlook,
    compute_market_stats,
    compute_recency_shares,
    count_skills,
    count_top_employers,
    normalize_annual_salary,
    percentile,
)


def test_salary_normalisation_ignores_predicted_and_converts_periods():
    # Predicted salary must be ignored (not counted as disclosed or excluded).
    predicted = {"salary_min": 50000, "salary_max": 70000, "salary_is_predicted": 1}
    assert normalize_annual_salary(predicted, "USD") == (None, False)

    # Hourly USD -> annual (* 2080)
    hourly = {"salary_min": 40, "salary_max": 60, "salary_is_predicted": 0}
    assert normalize_annual_salary(hourly, "USD") == (104000.0, False)

    # Monthly INR -> annual (* 12)
    monthly_inr = {"salary_min": 80000, "salary_max": 100000, "salary_is_predicted": "0"}
    assert normalize_annual_salary(monthly_inr, "INR") == (1080000.0, False)

    # Out-of-bounds annual USD -> excluded
    absurd = {"salary_min": 5_000_000, "salary_max": 6_000_000, "salary_is_predicted": 0}
    assert normalize_annual_salary(absurd, "USD") == (None, True)


def test_percentile_calculations():
    vals = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert percentile(vals, 0.25) == 200.0
    assert percentile(vals, 0.50) == 300.0
    assert percentile(vals, 0.75) == 400.0
    assert percentile([123.0], 0.50) == 123.0
    assert percentile([], 0.50) == 0.0


def test_skill_alias_merge_and_once_per_posting_counting():
    extractions = [
        PostingExtraction(
            posting_id="1",
            is_relevant=True,
            skills=["postgres", "PostgreSQL", "psql", "py"],
        ),
        PostingExtraction(
            posting_id="2",
            is_relevant=True,
            skills=["Python", "power bi", "powerbi"],
        ),
    ]
    top = count_skills(extractions, denominator=2)
    by_name = {s.skill: (s.count, s.pct) for s in top}
    assert by_name["Python"] == (2, 100.0)
    assert by_name["PostgreSQL"] == (1, 50.0)
    assert by_name["Power BI"] == (1, 50.0)


def test_top_employers_and_recency_shares():
    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    postings = [
        {"company": "Acme", "created": (now - timedelta(days=2)).isoformat()},
        {"company": "Acme", "created": (now - timedelta(days=10)).isoformat()},
        {"company": "Beta", "created": (now - timedelta(days=20)).isoformat()},
        {"company": "", "created": (now - timedelta(days=45)).isoformat()},
    ]
    employers = count_top_employers(postings)
    assert [(e.employer, e.count) for e in employers] == [("Acme", 2), ("Beta", 1)]

    p7, p14, p30 = compute_recency_shares(postings, now=now)
    assert p7 == 25.0
    assert p14 == 50.0
    assert p30 == 75.0


def test_confidence_thresholds():
    assert compute_confidence(30, consistent=True) == "High"
    assert compute_confidence(35, consistent=False) == "Medium"
    assert compute_confidence(10, consistent=True) == "Medium"
    assert compute_confidence(29, consistent=True) == "Medium"
    assert compute_confidence(9, consistent=True) == "Low"
    assert compute_confidence(0, consistent=True) == "Low"


def test_hiring_outlook_proxy():
    favourable = MarketStats(
        relevant_count=20,
        posted_last_7_days_pct=15.0,
        top_employers=[EmployerCount(employer="Solo", count=10)],
        salary_disclosure_pct=60.0,
    )
    assert compute_hiring_outlook(favourable) == "Favourable"

    hard = MarketStats(
        relevant_count=80,
        posted_last_7_days_pct=55.0,
        top_employers=[EmployerCount(employer="Many", count=5)],
        salary_disclosure_pct=10.0,
        salary_p25=100_000.0,
        salary_p75=220_000.0,
    )
    assert compute_hiring_outlook(hard) == "Hard to fill"


def test_compute_market_stats_end_to_end():
    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    postings = [
        {
            "id": "1",
            "company": "Acme",
            "salary_min": 800000,
            "salary_max": 1200000,
            "salary_is_predicted": 0,
            "created": (now - timedelta(days=3)).isoformat(),
            "currency": "INR",
        },
        {
            "id": "2",
            "company": "Beta",
            "salary_min": 1200000,
            "salary_max": 1600000,
            "salary_is_predicted": 0,
            "created": (now - timedelta(days=12)).isoformat(),
            "currency": "INR",
        },
        {
            "id": "3",
            "company": "Gamma",
            "salary_min": 900000,
            "salary_max": 1100000,
            "salary_is_predicted": 1,  # predicted -> ignored
            "created": (now - timedelta(days=25)).isoformat(),
            "currency": "INR",
        },
        {
            "id": "4",
            "company": "NoiseCo",
            "salary_min": 500000,
            "salary_max": 600000,
            "salary_is_predicted": 0,
            "created": (now - timedelta(days=1)).isoformat(),
            "currency": "INR",
        },
    ]
    batch_results = [
        BatchResult(
            extractions=[
                PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL", "psql"]),
                PostingExtraction(posting_id="2", is_relevant=True, skills=["SQL", "Python"]),
                PostingExtraction(posting_id="3", is_relevant=True, skills=["Python"]),
                PostingExtraction(posting_id="4", is_relevant=False, skills=["Cooking"]),
            ]
        )
    ]

    stats = compute_market_stats(
        postings,
        batch_results,
        total_fetched=6,
        currency="INR",
        min_postings=15,
        now=now,
    )
    assert stats.total_fetched == 6
    assert stats.relevant_count == 3
    assert stats.salary_disclosed_count == 2
    assert stats.salary_disclosure_pct == 66.7
    assert stats.salary_median == 1200000.0
    assert stats.thin_data is True
    assert stats.top_skills[0].skill in {"Python", "SQL"}
    assert stats.top_skills[0].count == 2
