# AgenticAI — Project Context

> Context file for developers and AI agents working on this project.
> Updated for the improved `Financial_Advisor.py` (the main project file).
> The other versions in `../` (`financial_agent.py`, `2financial_ai_agent.py`,
> `financial_ai_agent.py`, `gemini_financial_ai_agent.py`, `langchainTest.py`)
> are **reference material only** — their useful ideas were merged into
> `Financial_Advisor.py`; they are not part of this project and several contain
> hardcoded API keys that should be rotated and never copied here.

## 1. What this project is

**AgenticAI**'s main project file is **`Financial_Advisor.py`** — a financial
assistant with three specialists behind one class, `SimpleFinancialAgent`:

1. **TEACHING** — explains investment concepts (LLM)
2. **CALCULATOR** — deterministic Python calculations + LLM explanation
3. **NEWS** — real NewsAPI headlines, plus optional yfinance market/stock data (LLM summary)

It is used two ways: interactively as a CLI (`python Financial_Advisor.py`), and
by `app.py`/`index.html` (kept working, but secondary — they are simple consumers
of `SimpleFinancialAgent`, not the focus of this project).

## 2. File map

| File | Purpose |
|---|---|
| `Financial_Advisor.py` | **The main project.** Calculators, parameter extraction, news/market data, prompts, routing, compliance disclaimer, CLI |
| `tests/test_financial_advisor.py` | Stdlib `unittest` suite (no key/network needed; fake LLM injected) |
| `app.py` | Flask consumer: `POST /ask` → `SimpleFinancialAgent.process_query()` (constructs one global agent at import) |
| `frontend/` | **React + Vite chatbot UI** (see §7.1). `src/App.jsx` posts `{query}` to `/ask`; Vite dev-proxies it to Flask |
| `index.html` | Legacy static web chat UI (superseded by `frontend/`); hardcodes `http://127.0.0.1:5000/ask` |
| `README.md` | Still only `# AgenticAI` |
| `.agents/skills/`, `skills-lock.json` | Installed agent skills (13; see §7.3) |

Deployment files: `requirements.txt` (backend deps + gunicorn) and
`render.yaml` (Render Blueprint) — see §7.2. Versions are unpinned.

## 3. Request flow

```
query ─▶ route_query() ─┬─▶ teaching_agent()    LLM + history
                        ├─▶ calculator_agent()  extract params → pure calculator → LLM explains (+history)
                        └─▶ news_agent()        NewsAPI / yfinance data → LLM summarises (+history)
          │
          ▼
apply_disclaimer() ─▶ append Human/AI pair to history (last 10 kept) ─▶ return
```

When the model supports tool calling (the normal deployed path), it runs
first instead of the keyword routing above: the model may call typed tools
(`TOOL_SCHEMAS` — the five calculators plus `market_news`, `market_summary`,
`stock_info`) over multiple steps, Python validates + executes each call
(`execute_tool()`), results are fed back as `ToolMessage`s, and a
verification gate (`_verify_tool_outcome()`) rejects answers that claim
results the tools did not produce (missing/invalid inputs → clarification;
unquoted calculator figures → the verified block is appended). If tool
calling is unavailable, errors, or the model answers a calculation/news
question without calling a tool, the keyword specialists above are the
fallback. Every query records human-readable progress `steps`
(`process_query_detailed()`), returned by `POST /ask` as `steps` and shown
in the UI under the reply ("What I did"); validation errors are HTTP 400.

## 4. Routing — `route_query()`

Checked in order:

1. **calculator** — `calculate`, `compute`, `how much`, `project`, `roi`,
   `return on investment`, `compound interest`, `retirement`, `retire`,
   `portfolio allocation`, `allocat`, `compare`
2. **news** (strong) — `news`, `latest`, `today`, `headline`
3. **teaching** (starters) — query starts with `what is`, `what's`, `what are`,
   `explain`, `how does`, `how do`, `define`, `difference between`, …
4. **news** (weak) — `market`, `stock`, `nasdaq`, `dow`, `s&p`, `index`, `indices`
5. **teaching** — default

This fixes the old misroute where "What is a stock?" went to the news agent.

## 5. Calculators (`calculator_agent`)

Parameters are extracted from the user's own sentence by deterministic regex
(`classify_calculator_query()` → `kind, params, missing`). **If a value is
missing, the agent asks for it — it never invents numbers** (the old version
silently used hardcoded $10,000 / 7% / 10 years etc.).

| Kind | Helper | Extracted inputs |
|---|---|---|
| `compound_interest` | `calculate_compound_interest(principal, rate, years, compounds_per_year=12)` | first $-amount (or bare number), first `%` (or `rate 0.07`), `N years` (not "years old"), monthly/annually/quarterly/weekly/daily |
| `roi` | `calculate_roi(initial, final, time_years=None)` | first two amounts; optional years → also annualised return |
| `portfolio_allocation` | `calculate_portfolio_allocation(risk_level, amount)` | amount; risk word if present, else stated `moderate` default |
| `retirement` | `calculate_retirement(current_age, retire_age, savings, monthly, return_rate)` | `30 years old` / `age 30`, `retire at 65`, `$X per month`, savings amount, first `%` |
| `compare_investments` | `compare_investments(r1, risk1, r2, risk2)` | first four percentages (return, risk, return, risk) → Sharpe verdict |

Helpers validate inputs and raise `ValueError` with a clear message
(e.g. principal ≤ 0, retire age ≤ current age, invalid risk level). The 0%
retirement-return case is handled (contributions simply add up) instead of
dividing by zero. Feature origins: ROI/annualised, comparison, retirement
guards and portfolio descriptions from `financial_agent.py`; user-number
extraction idea from `financial_ai_agent.py`.

## 6. News & market data (`news_agent`)

- `fetch_market_news(query, max_articles=5, api_key=None, timeout=5)` — NewsAPI
  `/v2/everything?q=<query>`; returns `None` on missing key/failure (never fake
  data); missing `source`/`description` fields are handled safely.
- `get_market_summary()` / `get_stock_info(ticker)` — optional `yfinance`
  (lazy import). Without it they return an explanatory "unavailable" string
  instead of raising. Invalid tickers raise `ValueError`.
- `news_agent` combines whichever data is available and tells the LLM to say
  plainly when data is unavailable, and not to predict prices/give trading advice.

## 7. Configuration & dependencies

Keys come from the **environment only** (no hardcoded keys in this file):

```bash
export GOOGLE_API_KEY="..."   # required (Gemini)
export NEWS_API_KEY="..."     # optional (real headlines)
# optional: GEMINI_MODEL=gemini-3.5-flash-lite  (default), FLASK_* handled by app.py
# NOTE: gemini-2.5-flash now returns 404 "no longer available to new users" for
# new API keys (live-verified 2026-12-22); gemini-3.5-flash-lite is the successor
# Google recommends. Its responses use structured content blocks
# ([{'type': 'text', 'text': ..., 'extras': {'signature': ...}}]), which
# _content_to_text() flattens to plain text (signature extras are dropped).
```

Dependencies (unpinned, listed in `requirements.txt`): `flask`,
`flask-cors`, `langchain-google-genai`, `langchain-core`, `requests` (news),
`gunicorn` (production server), optional `yfinance`. LangChain/`requests`
are imported lazily, so the pure calculators, extraction, routing and tests
run with the stdlib alone — `ChatGoogleGenerativeAI` import failure surfaces
as a clear `RuntimeError` only when the agent is actually constructed without
an injected LLM.

Run:

```bash
python Financial_Advisor.py            # CLI (prints env-var instructions if key missing)
python -m unittest discover -s tests -v  # tests (32, no key/network needed)
```

### 7.1 Web UI (React + Vite, in `frontend/`)

```bash
# Terminal 1: backend (repo root, keys set as above)  -> http://127.0.0.1:5000
python app.py
# Terminal 2: UI
cd frontend && npm install && npm run dev   # -> http://localhost:5173
npm run build                               # production bundle in frontend/dist/
```

The UI uses a dark gray-to-black theme; only user messages have bubbles
(assistant replies are plain text),
suggestion chips, a "Thinking…" state, and friendly errors (including a hint
when the backend isn't reachable). In dev, `vite.config.js` proxies `/ask`
to Flask, so the UI fetches the relative `/ask` URL; for a separately deployed
build, set `VITE_API_URL` (see `frontend/.env.example`).

### 7.2 Deploying the backend

Backend = Flask `app.py` served by gunicorn (`app:app`). The repo root has
`requirements.txt` and a Render Blueprint (`render.yaml`); the frontend
deploys separately.

**Render (easiest, git-connected):**

1. Push the latest code to GitHub (`main`).
2. In the Render dashboard: *New → Blueprint* (or *Web Service*), connect the
   `AgenticAI` repo. With the Blueprint, settings come from `render.yaml`:
   build `pip install -r requirements.txt`,
   start `gunicorn app:app --timeout 120`.
3. When prompted, set env vars: `GOOGLE_API_KEY` (required), `NEWS_API_KEY`
   (optional). `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` in the
   Blueprint. Never commit real keys.
4. Deploy. Your backend URL looks like
   `https://agenticai-backend.onrender.com`; test with
   `POST /ask {"query": "explain diversification"}`.
   Note: the free plan spins down when idle — the first request after idle
   can take ~a minute (cold start).

**Any other host (Railway, Fly.io, a VPS):** same recipe —
install `requirements.txt`, set the env vars above, and run
`gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120`
(most hosts inject `$PORT`; locally `python app.py` also honours `$PORT`,
default 5000). Keep `FLASK_DEBUG` unset in production.

After deploying, point the frontend at it: deploy `frontend/` (e.g. Vercel,
with root directory `frontend`) with
`VITE_API_URL=https://<your-backend>/ask`.

### 7.3 Installed agent skills (`.agents/skills/`)

13 skills, recorded in `skills-lock.json`:

- **Python** (from the `asciifetch` project): `python-code-quality`,
  `python-design-patterns`, `python-error-handling`, `python-project-structure`
- **AI agents** (from `mayurrathi/awesome-agent-skills`): `ai-agent-bundle`,
  `ai-agent-development`, `ai-agents-architect`, `ai-dev-workflows`,
  `ai-engineer`, `ai-ml`
- **UI** (used by the Portfolio project — its `context.md` credits UI/UX Pro Max
  and frontend-design for its visual system; `ui-styling` covers its
  shadcn/ui + Tailwind stack): `frontend-design`, `ui-ux-pro-max`, `ui-styling`

## 8. Agent behaviour

- **Constructor injection:** `SimpleFinancialAgent(api_key=None, model=None,
  temperature=0.7, llm=None)`. Pass a fake `llm` (with `.invoke(messages)`)
  in tests. Missing key raises `ValueError` explaining the env var.
- **History:** all three specialists receive `conversation_history`; after each
  query the pair is appended and truncated to the last 10 messages.
- **Compliance (`apply_disclaimer`, from `langchainTest.py`):** every response
  gets the suffix *"educational information only, not financial advice"*;
  if the LLM text positively promises guaranteed returns (a "guarantee"
  sentence with no negation), a warning is prepended — responsible phrasing
  like "returns are not guaranteed" does not trigger it. Prompts also forbid
  personalised advice/promises.
- **Live-verified (2026-12-22):** with a valid key, teaching/calculator/news
  all answer correctly on `gemini-3.5-flash-lite`; see §7 note on the model
  change and structured-content handling.
- **Validation:** `process_query("   ")` raises `ValueError`.

## 9. Known limitations (remaining)

1. **Extraction is heuristic regex**, not NLP: unusual phrasings ("invested a
   ten-thousand-dollar lump sum a decade ago") will report missing values and
   ask — honest, but limited. Retirement savings fallback takes the first
   currency amount that isn't the monthly contribution.
2. **Web layer unchanged:** `app.py` still builds one global agent at import
   (shared history across web users; needs `GOOGLE_API_KEY` in the environment
   before startup), `index.html` still hardcodes `127.0.0.1:5000` and has no
   fetch error handling. Fixing those is out of scope for the main file.
3. **Unpinned dependencies** in `requirements.txt`; no packaging
   (`pyproject.toml`) yet. The backend is deploy-ready via gunicorn
   (see §7.2), but `app.py` still constructs one global agent at import,
   so a missing `GOOGLE_API_KEY` fails startup rather than degrading.
4. NewsAPI `q=` uses the raw user sentence; long questions may return weaker
   results. yfinance data can be delayed and `info` fields vary by ticker.
5. ⚠️ **Rotate the API keys hardcoded in the reference versions** in `../`
   (Google/OpenAI/NewsAPI keys in `financial_ai_agent.py`,
   `gemini_financial_ai_agent.py`, `financial_agent.py`, `langchainTest.py`,
   and the parent `Financial_Advisor.py` copy). They must not be copied into
   this repo; `bc739fd` already removed keys from AgenticAI history.

## 10. What was borrowed from the reference versions

| Source version | Borrowed into `Financial_Advisor.py` |
|---|---|
| `financial_agent.py` | ROI + annualised return, investment comparison (Sharpe), retirement 0%-guard + contributed/gains breakdown, portfolio descriptions, NewsAPI with `timeout=5`, yfinance summary/stock info, richer education prompts |
| `2financial_ai_agent.py` | env-var-only keys, history passed to every specialist, "education, not specific advice" guardrails |
| `financial_ai_agent.py` | calculators acting on the user's actual numbers |
| `langchainTest.py` | compliance step → `apply_disclaimer()` |
| `gemini_financial_ai_agent.py` | richer teaching-topic prompt list (its simulated news data was deliberately *not* reused) |
