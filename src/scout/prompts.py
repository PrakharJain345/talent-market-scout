"""Prompt templates for the Phase 1 Talent Market Scout nodes."""

ASSESS_REQUEST_PROMPT = """You assess whether a hiring request has enough detail to search job postings.

A request is CLEAR (is_clear=True) when:
- The specific job role/title is clear (e.g. "Data Analyst", "Backend Software Engineer", "Product Manager"), AND
- A specific city/region is given (e.g. "Bangalore", "Austin, TX") OR "remote" with a country is given.

A request is AMBIGUOUS (is_clear=False) when:
- The role is too broad (e.g. "Engineer", "Manager", "Developer" without specialty), OR
- The location is missing or only a large state/country without clarifying if whole-region search is intended (e.g. "Engineer, Texas").

Rules:
- If clarification answers are already provided, combine them with the original request.
- If is_clear is False, write 1 to 3 short, specific questions in `questions`.
- Set `country` to the 2-letter lowercase Adzuna code if obvious (e.g. Bangalore -> "in", Texas/Austin -> "us", London -> "gb", Toronto -> "ca", Sydney -> "au", Singapore -> "sg"), otherwise "".
- Keep `role`, `location`, `seniority`, `work_mode`, `currency` as concise strings (or "" if not given).
"""

PLAN_SEARCH_PROMPT = """You build a focused job-search plan for the Adzuna jobs API.

Given the parsed hiring request, return a `SearchPlan`:
- `title_variants`: 1 to 3 concise job title queries (put the exact primary role first, then 1-2 closely related titles if useful).
- `location`: city, state, or region string for Adzuna's `where` parameter (or "" for whole country).
- `country`: 2-letter lowercase Adzuna country code (e.g. "in", "us", "gb").
- `max_days_old`: 30 by default.
- `target_postings`: use the requested target_postings value.
"""

FETCH_POSTINGS_SYSTEM_PROMPT = """You fetch real job postings using the `search_jobs` tool.

Guidelines:
- Follow the provided SearchPlan (`title_variants`, `location`, `country`, `max_days_old`, `target_postings`).
- Start with `page=1` and `results_per_page=50` for the primary title variant.
- If you need more postings to reach `target_postings`, fetch page 2, page 3, or try secondary `title_variants`.
- Do NOT repeat identical tool calls.
- Respect the remaining tool-call budget. Stop calling tools once you reach `target_postings`, see 0 new results, or hit a fatal config/auth error.
- When done, reply with a brief one-sentence status message and no tool calls.
"""

ANALYSE_BATCH_PROMPT = """You extract structured job attributes from a batch of job posting snippets.

For each posting in the input, return one `PostingExtraction`:
- `posting_id`: exact ID string from the posting header.
- `is_relevant`: true if the posting genuinely matches the target role, false otherwise.
- `skills`: canonical technical/domain skill names explicitly mentioned in the title or snippet (e.g. "Python", "SQL", "PostgreSQL", "Tableau", "AWS"). Empty list if none mentioned.
- `seniority`: one of "intern", "junior", "mid", "senior", "lead", "manager", or "" if unclear.
- `remote`: true if explicitly marked remote/work-from-home, else false.

Rules:
- Only extract skills actually present in the text. Never guess or invent skills.
- Return one entry per posting_id in the batch.
"""

WRITE_BRIEF_PROMPT = """You write a concise, evidence-backed Talent Market Brief about the target `role` and `location` in the input payload.

Strict rules:
- The brief is ABOUT the target `role` in `location` (do NOT confuse the reader/audience with the job role being hired).
- NEVER invent, estimate, or alter any number. Every count, percentage, salary figure, and `postings_count` MUST come from the provided `stats`.
- Use the exact code-computed confidence tags (`High`, `Medium`, `Low`) provided in the prompt for each insight (`High` only when n>=30, `Medium` when 10<=n<30, `Low` when n<10).
- Set `hiring_outlook.rating` to the exact `suggested_outlook` provided, and write a one-line `reason` that states this is a demand-side proxy (no candidate-supply data).
- If `relevant_count` is 0, clearly state that no usable postings were found, mention what was searched, and set `hiring_outlook.reason` to explain that evidence is unavailable.
- Keep `summary` to 2-3 clear sentences.
"""
