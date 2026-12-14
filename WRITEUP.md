# Technical Write-Up: Talent Market Scout Agent

## 1. Architecture

The agent is implemented as an explicit LangGraph `StateGraph` (`src/scout/graph.py`) with typed state (`AgentState` in `src/scout/state.py`):

1. **Intake & Clarification (`intake`, `assess_request`, `ask_user`):** `assess_request` uses Gemini (`FAST_MODEL` via `init_chat_model(..., model_provider="google_genai")`) with structured output (`ClarityCheck`). `route_after_assess` routes clear requests to `plan_search`, ambiguous requests (`clarify_rounds < 2`) to `ask_user`, and unresolved requests after 2 rounds to `plan_search` with recorded assumptions.
2. **Planning & Fetching (`plan_search`, `approve_plan`, `fetch_postings`, `fetch_tools`, `clean_postings`):** `BRIEF_MODEL` with `search_jobs` bound fetches pages up to `MAX_TOOL_CALLS_PER_FETCH`. `fetch_tool_node` writes full postings to `raw_postings` (`operator.add` reducer) and returns only short count/title summaries in `ToolMessage` to keep context small. `clean_postings` deduplicates by ID and `(title, company, location)` and filters irrelevant titles.
3. **Broadening & Parallel Batch Analysis (`route_after_clean`, `broaden_search`, `analyse_batch`, `merge_analysis`):** If `len(postings) < MIN_POSTINGS` and `retries < 2`, `broaden_search` loosens dates/titles (retry 1) or location/seniority (retry 2). Otherwise, `route_after_clean` fans out batches of 50 via LangGraph `Send` to `analyse_batch`, which extracts `PostingExtraction` per posting using `FAST_MODEL` with 2 malformed-output retries + optional `FALLBACK_MODEL`.
4. **Deterministic Stats & Brief (`stats.py`, `write_brief`, `render_outputs`):** **The LLM extracts; Python computes.** All medians, 25th–75th percentiles, skill alias merges, employer counts, recency shares, confidence tags (`High` / `Medium` / `Low`), and demand-side outlook signals are computed in `stats.py`. `write_brief` writes narrative around those numbers into `MarketBrief`, and `render_outputs` writes `brief.json` and `brief.md`.

## 2. Human-in-the-Loop

- Both `ask_user` and `approve_plan` call LangGraph `interrupt(payload)` with **no side effects before `interrupt()`**, because LangGraph re-runs the interrupted node from the top on resume.
- Runs are compiled with `MemorySaver` and keyed by `thread_id`. Both `cli.py` and `app/streamlit_app.py` (`@st.cache_resource` + `st.session_state.thread_id`) resume paused runs with `Command(resume=...)` on the same `thread_id`.

## 3. Honest Failure Modes

- **Demand-side proxy only:** No candidate-supply data exists; `HiringOutlook` is a demand-side proxy (volume, employer concentration, 7-day freshness, pay disclosure/spread).
- **Truncated snippets:** Adzuna descriptions are short snippets, so skills can be under-counted.
- **Low pay disclosure:** Predicted salaries (`salary_is_predicted=1`) are excluded; markets like India often have `Low` or `Medium` confidence on pay.
- **Single-currency assumption:** No FX conversion is performed.
- **In-memory checkpoints:** `MemorySaver` loses paused threads if the process restarts.
- **Free-tier rate limits:** Concurrency (`MAX_CONCURRENCY`), pacing (`LLM_MIN_DELAY_SECONDS`), and `tenacity` backoff mitigate Gemini 429s, but large 300+ posting runs take longer under strict RPM caps.

## 4. What's Next

- Persistent checkpointer (`SqliteSaver` or `PostgresSaver`) so paused runs survive restarts.
- LangGraph `InMemoryStore` / persistent `Store` to remember user preferences (default country, currency, seniority).
- Multi-location / multi-role comparison in one brief.
- Evaluation suite against a hand-labelled set of postings to measure skill-extraction precision/recall.
- Second jobs source for coverage and cross-checking.
