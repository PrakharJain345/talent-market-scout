# Talent Market Scout Agent

**Live App:** https://talent-market-scout-cs.streamlit.app/

An evidence-backed hiring market scout built with **Python**, **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API**.

Given a hiring request (e.g. `"Data Analyst, Bangalore"` or `"Engineer, Texas"`), the agent checks if the request is clear, pauses for clarification if needed, fetches and deduplicates real job postings, analyses them in parallel batches, computes all market numbers in Python, and produces a structured JSON + Markdown brief.

## Setup

```powershell
git clone <repo-url>
cd "Joveo AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env`:
- `GOOGLE_API_KEY`: Google Gemini API key
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: Adzuna developer credentials
- Optional: `ENABLE_PLAN_APPROVAL=true` to enable the second pause (`approve_plan`)

## How to Run

### Terminal CLI
```powershell
python cli.py "Data Analyst, Bangalore"
python cli.py "Engineer, Texas"
```

### Streamlit Web UI
```powershell
streamlit run app/streamlit_app.py
```

### Tests & Lint
```powershell
pytest -v
ruff check .
```

## Design Summary

- **Explicit `StateGraph` (`src/scout/graph.py`):** Typed `AgentState` with `operator.add` and `add_messages` reducers.
- **Human-in-the-Loop (`interrupt` + `Command(resume=...)`):**
  1. `ask_user` pauses when the request is ambiguous (up to 2 rounds, then proceeds with explicit assumptions).
  2. `approve_plan` (optional, `ENABLE_PLAN_APPROVAL=true`) lets the user approve or edit the `SearchPlan`.
- **Tool Calling (`src/scout/tools/jobs.py`):** `search_jobs` wraps Adzuna with `httpx` timeouts, `tenacity` backoff on 429/5xx, and `.cache/` dev caching. A custom tool node stores full postings in state and returns only short summaries to the LLM.
- **LLM Extracts, Python Computes (`src/scout/stats.py`):** `analyse_batch` fans out in batches of `BATCH_SIZE` via LangGraph `Send`. All counts, salary percentiles, skill alias merges, confidence tags, and outlook signals are computed deterministically in Python.

## Known Limitations

- Demand-side data only (no candidate-supply data); hiring outlook is a proxy.
- Adzuna descriptions are truncated snippets, so niche skills can be under-counted.
- Salary disclosure rates vary by country; predicted salaries (`salary_is_predicted=1`) are excluded.
- `MemorySaver` stores checkpoints in process memory; server restarts lose paused runs.
