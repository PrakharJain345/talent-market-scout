"""Adzuna jobs API client exposed as a LangChain @tool with retry and local cache."""

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from scout.config import get_settings

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "es": "EUR",
    "it": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "ch": "CHF",
    "mx": "MXN",
}


class _RetryableApiError(Exception):
    """Raised on 429 or 5xx responses so tenacity can retry with backoff."""


def get_currency_for_country(country: str) -> str:
    """Return the default 3-letter currency code for an Adzuna country code."""
    return COUNTRY_TO_CURRENCY.get(country.strip().lower(), "")


def _cache_path(cache_dir: Path, params: dict[str, Any]) -> Path:
    """Build a deterministic file path inside .cache/ for one search query."""
    serialized = json.dumps(params, sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"adzuna_{digest}.json"


def _normalize_posting(raw: dict[str, Any], country: str) -> dict[str, Any]:
    """Keep only the fields we analyse and cite, dropping bulky Adzuna metadata."""
    company = (raw.get("company") or {}).get("display_name") or ""
    location = (raw.get("location") or {}).get("display_name") or ""
    # Adzuna can return salary_is_predicted as "0"/"1", 0/1, or bool.
    raw_predicted = raw.get("salary_is_predicted")
    try:
        is_predicted = bool(int(raw_predicted)) if raw_predicted is not None else False
    except (TypeError, ValueError):
        is_predicted = bool(raw_predicted)

    return {
        "id": str(raw.get("id", "")),
        "title": str(raw.get("title", "")).strip(),
        "company": str(company).strip(),
        "location": str(location).strip(),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": is_predicted,
        "created": str(raw.get("created", "")),
        "description": str(raw.get("description", "")).strip(),
        "redirect_url": str(raw.get("redirect_url", "")),
        "country": country,
        "currency": get_currency_for_country(country),
    }


@retry(
    retry=retry_if_exception_type(
        (_RetryableApiError, httpx.TimeoutException, httpx.TransportError)
    ),
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _request_adzuna(url: str, query_params: dict[str, Any]) -> dict[str, Any]:
    """Perform one GET request against Adzuna with timeout and retry on 429/5xx."""
    with httpx.Client(timeout=15.0) as client:
        response = client.get(url, params=query_params)
    if response.status_code == 429 or 500 <= response.status_code < 600:
        raise _RetryableApiError(f"Adzuna HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()


def fetch_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "in",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Fetch and normalize one page of Adzuna jobs, using .cache/ during dev."""
    settings = get_settings()
    country_code = country.strip().lower() or settings.default_country
    if country_code not in COUNTRY_TO_CURRENCY:
        supported = ", ".join(sorted(COUNTRY_TO_CURRENCY))
        return {
            "ok": False,
            "error": f"Unsupported country code '{country_code}'. Supported: {supported}",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }

    safe_page = max(1, page)
    safe_limit = max(1, min(50, results_per_page))
    safe_days = max(1, max_days_old)

    cache_key_data = {
        "country": country_code,
        "page": safe_page,
        "what": what.strip(),
        "where": where.strip(),
        "max_days_old": safe_days,
        "results_per_page": safe_limit,
    }
    cache_file = _cache_path(settings.cache_dir, cache_key_data)
    if cache_file.exists():
        try:
            cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_payload["cached"] = True
            return cached_payload
        except (OSError, json.JSONDecodeError):
            # Ignore a corrupt cache file and re-fetch from the API.
            pass

    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment/.env.",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }

    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{safe_page}"
    query_params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what.strip(),
        "results_per_page": safe_limit,
        "max_days_old": safe_days,
        "sort_by": "date",
        "content-type": "application/json",
    }
    if where.strip():
        query_params["where"] = where.strip()

    try:
        data = _request_adzuna(url, query_params)
    except _RetryableApiError as exc:
        return {
            "ok": False,
            "error": f"Adzuna failed after retries: {exc}",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }
    except httpx.TimeoutException:
        return {
            "ok": False,
            "error": "Adzuna request timed out after retries.",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        return {
            "ok": False,
            "error": f"Adzuna returned HTTP {status} for {country_code} page {safe_page}.",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "error": f"Adzuna network error: {exc}",
            "postings": [],
            "total_available": 0,
            "cached": False,
        }

    raw_results = data.get("results") or []
    postings = [_normalize_posting(item, country_code) for item in raw_results]
    result = {
        "ok": True,
        "error": "",
        "postings": postings,
        "count": len(postings),
        "total_available": int(data.get("count") or len(postings)),
        "cached": False,
    }

    # Persist successful responses so repeated local runs save API quota.
    try:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass

    return result


@tool
def search_jobs(
    what: str,
    where: str = "",
    country: str = "in",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Search Adzuna job postings for a role title and location.

    Args:
        what: Job title or keywords (e.g. "Data Analyst").
        where: City, state, or region (e.g. "Bangalore" or "Texas"). Leave empty for whole country.
        country: 2-letter lowercase Adzuna country code (e.g. "in", "us", "gb").
        max_days_old: Maximum posting age in days (e.g. 30).
        page: 1-based page number to fetch.
        results_per_page: Number of results per page (1 to 50).
    """
    return fetch_adzuna_jobs(
        what=what,
        where=where,
        country=country,
        max_days_old=max_days_old,
        page=page,
        results_per_page=results_per_page,
    )
