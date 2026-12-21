"""AgenticAI - Financial Advisor (main project file).

A small multi-agent financial assistant with three specialists:

1. TEACHING   - explains investment concepts (LLM only)
2. CALCULATOR - deterministic Python calculations (compound interest, ROI,
                portfolio allocation, retirement projection, investment
                comparison) with an LLM explanation on top
3. NEWS       - summarises real headlines from NewsAPI and, when the optional
                ``yfinance`` package is installed, real market/stock data

The assistant is used both interactively (``python Financial_Advisor.py``) and
by the Flask app in ``app.py`` which imports :class:`SimpleFinancialAgent`.

Configuration (never hardcode keys):

* ``GOOGLE_API_KEY`` - required for the Gemini LLM. Set it in the environment.
* ``NEWS_API_KEY``   - optional, enables real headlines in the news agent.
* ``GEMINI_MODEL``   - optional, defaults to ``gemini-3.5-flash-lite``
  (``gemini-2.5-flash`` returns 404 for new API keys, live-verified).

Every response ends with an educational-only disclaimer, and any claim of
"guaranteed" returns in an LLM reply gets an explicit warning prepended.
"""

import logging
import os
import re

__all__ = [
    "GOOGLE_API_KEY",
    "NEWS_API_KEY",
    "DISCLAIMER",
    "TEACHING_PROMPT",
    "CALCULATOR_PROMPT",
    "NEWS_PROMPT",
    "calculate_compound_interest",
    "calculate_portfolio_allocation",
    "calculate_retirement",
    "calculate_roi",
    "compare_investments",
    "fetch_market_news",
    "get_market_summary",
    "get_stock_info",
    "classify_calculator_query",
    "apply_disclaimer",
    "SimpleFinancialAgent",
    "main",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration - read from the environment, never hardcoded in source.
# ---------------------------------------------------------------------------

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

DISCLAIMER = (
    "Disclaimer: This is educational information only, not financial advice. "
    "Please do your own research (and consider a licensed advisor) before "
    "making investment decisions."
)

# ---------------------------------------------------------------------------
# Message types. Prefer LangChain's; fall back to tiny stand-ins so this
# module (and its pure helpers/tests) imports with only the stdlib.
# ---------------------------------------------------------------------------

try:  # pragma: no cover - exercised only when langchain-core is installed
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
except ImportError:  # pragma: no cover - fallback path

    class _Message:
        def __init__(self, content=""):
            self.content = content

        def __repr__(self):
            return f"{type(self).__name__}(content={self.content!r})"

    class HumanMessage(_Message):
        pass

    class AIMessage(_Message):
        pass

    class SystemMessage(_Message):
        pass


def _content_to_text(content):
    """Normalize an LLM response's ``content`` to plain text.

    Newer Gemini models return structured content blocks, e.g.
    ``[{'type': 'text', 'text': '...', 'extras': {'signature': '...'}}]``,
    instead of a plain string. Join the text blocks and drop everything
    else (signatures/extras must never reach the user).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        parts = []
        for item in content:
            text = _content_to_text(item)
            if text:
                parts.append(text)
        return "".join(parts)
    text = getattr(content, "text", None)
    return text if isinstance(text, str) else str(content)


def _create_llm(api_key, model, temperature):
    """Create the Gemini chat model, importing LangChain lazily."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise RuntimeError(
            "langchain-google-genai is not installed. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return ChatGoogleGenerativeAI(
        model=model, temperature=temperature, google_api_key=api_key
    )


# ---------------------------------------------------------------------------
# Input validation helpers (fail fast with clear messages)
# ---------------------------------------------------------------------------


def _require_positive(name, value):
    if value is None or float(value) <= 0:
        raise ValueError(f"'{name}' must be positive, got {value!r}")
    return float(value)


def _require_non_negative(name, value):
    if value is None or float(value) < 0:
        raise ValueError(f"'{name}' must be >= 0, got {value!r}")
    return float(value)


# ---------------------------------------------------------------------------
# Pure calculators - deterministic, no LLM, individually testable.
# Each returns a formatted string and raises ValueError on bad input.
# ---------------------------------------------------------------------------


def calculate_compound_interest(principal, rate, years, compounds_per_year=12):
    """Compound-interest growth.

    Args:
        principal: initial amount (> 0).
        rate: annual rate as a decimal (0.07 means 7%).
        years: investment period in years (>= 0).
        compounds_per_year: compounding frequency (12 = monthly, 1 = annual).
    """
    principal = _require_positive("principal", principal)
    _require_non_negative("years", years)
    if compounds_per_year <= 0:
        raise ValueError(f"'compounds_per_year' must be positive, got {compounds_per_year!r}")
    rate = float(rate)
    years = float(years)
    amount = principal * (1 + rate / compounds_per_year) ** (compounds_per_year * years)
    interest = amount - principal
    return f"""
   Compound Interest:
   Initial: ${principal:,.2f}
   Rate: {rate * 100:.1f}% annually
   Time: {years:g} years
   Compounding: {compounds_per_year:g}x per year

   Final Amount: ${amount:,.2f}
   Interest Earned: ${interest:,.2f}
   Total Return: {(interest / principal) * 100:.1f}%
"""


def calculate_roi(initial_investment, final_value, time_years=None):
    """Return on investment, with annualised return when a period is given."""
    initial_investment = _require_positive("initial_investment", initial_investment)
    final_value = _require_non_negative("final_value", final_value)
    profit = final_value - initial_investment
    total_return = (profit / initial_investment) * 100
    lines = f"""
   Return on Investment (ROI):
   Initial Investment: ${initial_investment:,.2f}
   Final Value: ${final_value:,.2f}

   Total Return: {total_return:+.2f}%
"""
    if time_years is not None:
        time_years = _require_positive("time_years", time_years)
        annualized = (((final_value / initial_investment) ** (1 / time_years)) - 1) * 100
        lines += f"   Annualized Return: {annualized:+.2f}% over {time_years:g} years\n"
    lines += f"   Profit/Loss: ${profit:+,.2f}\n"
    return lines


PORTFOLIO_ALLOCATIONS = {
    "conservative": {
        "alloc": {"Stocks": 30, "Bonds": 50, "Cash": 20},
        "description": "Focus on capital preservation with steady income",
    },
    "moderate": {
        "alloc": {"Stocks": 60, "Bonds": 30, "Cash": 10},
        "description": "Balanced approach for growth with some stability",
    },
    "aggressive": {
        "alloc": {"Stocks": 80, "Bonds": 15, "Cash": 5},
        "description": "Maximum growth potential with higher volatility",
    },
}


def calculate_portfolio_allocation(risk_level, amount):
    """Recommended Stocks/Bonds/Cash split for a risk profile and amount."""
    amount = _require_positive("amount", amount)
    key = str(risk_level).strip().lower()
    if key not in PORTFOLIO_ALLOCATIONS:
        valid = ", ".join(sorted(PORTFOLIO_ALLOCATIONS))
        raise ValueError(f"Invalid risk level {risk_level!r}. Use one of: {valid}")
    entry = PORTFOLIO_ALLOCATIONS[key]
    result = f"\n{key.title()} Portfolio (${amount:,.0f}):\n{entry['description']}\n"
    for asset, pct in entry["alloc"].items():
        result += f"   • {asset}: {pct}% → ${amount * pct / 100:,.0f}\n"
    return result


def calculate_retirement(current_age, retire_age, savings, monthly, return_rate):
    """Retirement projection. Handles a 0% return rate without crashing."""
    current_age = int(current_age)
    retire_age = int(retire_age)
    if retire_age <= current_age:
        raise ValueError(
            f"Retirement age ({retire_age}) must be greater than current age ({current_age})"
        )
    _require_non_negative("savings", savings)
    _require_non_negative("monthly", monthly)
    _require_non_negative("return_rate", return_rate)
    savings, monthly, return_rate = float(savings), float(monthly), float(return_rate)

    years = retire_age - current_age
    months = years * 12
    monthly_rate = return_rate / 12

    fv_current = savings * (1 + return_rate) ** years
    if monthly_rate > 0:
        fv_monthly = monthly * (((1 + monthly_rate) ** months - 1) / monthly_rate)
    else:  # 0% return: contributions simply add up
        fv_monthly = monthly * months
    total = fv_current + fv_monthly
    total_contributed = savings + monthly * months

    return f"""
   Retirement Projection:
   Current age: {current_age}
   Retire at: {retire_age}

   Starting savings: ${savings:,.0f}
   Monthly contribution: ${monthly:,.0f}
   Expected return: {return_rate * 100:.1f}%

   PROJECTED AT RETIREMENT:
   Total: ${total:,.0f}
   (Current savings grows to: ${fv_current:,.0f})
   (Monthly contributions grow to: ${fv_monthly:,.0f})
   (Total contributed: ${total_contributed:,.0f})
   (Investment gains: ${total - total_contributed:,.0f})
"""


def compare_investments(investment1_return, investment1_risk, investment2_return, investment2_risk):
    """Compare two investments by Sharpe ratio (2% risk-free rate assumed)."""
    for name, value in [
        ("investment1_risk", investment1_risk),
        ("investment2_risk", investment2_risk),
    ]:
        _require_positive(name, value)
    risk_free_rate = 2.0
    sharpe1 = (investment1_return - risk_free_rate) / investment1_risk
    sharpe2 = (investment2_return - risk_free_rate) / investment2_risk
    if sharpe1 > sharpe2:
        verdict = "Investment 1 offers better risk-adjusted returns"
    elif sharpe2 > sharpe1:
        verdict = "Investment 2 offers better risk-adjusted returns"
    else:
        verdict = "Both investments have similar risk-adjusted returns"
    return f"""
   Investment Comparison:
                       Investment 1    Investment 2
   Expected Return:    {investment1_return:.1f}%          {investment2_return:.1f}%
   Risk (Std Dev):     {investment1_risk:.1f}%           {investment2_risk:.1f}%
   Sharpe Ratio:       {sharpe1:.2f}            {sharpe2:.2f}

   Sharpe Ratio = Return per unit of risk (higher is better)
   {verdict}
"""


# ---------------------------------------------------------------------------
# Parameter extraction from free-text queries.
# Deterministic regex extraction only: if a value cannot be found we report
# it as missing and ask the user, instead of inventing numbers.
# ---------------------------------------------------------------------------

_NUMBER = r"(\d[\d,]*(?:\.\d+)?)"


def _to_float(text):
    return float(text.replace(",", ""))


def _currency_amounts(query):
    """Amounts explicitly marked with $ or ₹, in order of appearance."""
    return [_to_float(m.group(1)) for m in re.finditer(rf"(?:\$|₹)\s*{_NUMBER}", query)]


def _percentages(query):
    return [
        float(m.group(1))
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", query, re.IGNORECASE)
    ]


def _years_value(query):
    """First 'N years' that is not an age ('30 years old')."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*years?\b(?!\s*old)", query, re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    return int(value) if value.is_integer() else value


def _bare_amounts(query):
    """Numbers that are neither percentages nor 'N years' values."""
    excluded_spans = [
        m.span() for m in re.finditer(r"\d+(?:\.\d+)?\s*(?:%|percent\b|years?\b)", query, re.I)
    ]

    def _excluded(span):
        return any(span[0] >= s[0] and span[1] <= s[1] for s in excluded_spans)

    amounts = _currency_amounts(query)
    currency_spans = [m.span() for m in re.finditer(rf"(?:\$|₹)\s*{_NUMBER}", query)]
    for match in re.finditer(r"\d[\d,]*(?:\.\d+)?", query):
        if _excluded(match.span()):
            continue
        if any(match.span() == s or (match.span()[0] >= s[0] and match.span()[1] <= s[1]) for s in currency_spans):
            continue
        amounts.append(_to_float(match.group(0)))
    return amounts


def _first_amount(query):
    amounts = _currency_amounts(query) or _bare_amounts(query)
    return amounts[0] if amounts else None


def _extract_compound_params(query):
    params, missing = {}, []
    principal = _first_amount(query)
    if principal is None:
        missing.append("principal (initial amount, e.g. $10,000)")
    else:
        params["principal"] = principal

    percents = _percentages(query)
    decimal_rate = re.search(r"rate\s*(?:of\s*)?(0\.\d+)", query, re.IGNORECASE)
    if percents:
        params["rate"] = percents[0] / 100
    elif decimal_rate:
        params["rate"] = float(decimal_rate.group(1))
    else:
        missing.append("annual interest rate (e.g. 7%)")

    years = _years_value(query)
    if years is None:
        missing.append("time period in years (e.g. 10 years)")
    else:
        params["years"] = years

    lower = query.lower()
    for keyword, frequency in [
        ("monthly", 12),
        ("annually", 1),
        ("yearly", 1),
        ("quarterly", 4),
        ("weekly", 52),
        ("daily", 365),
    ]:
        if keyword in lower:
            params["compounds_per_year"] = frequency
            break
    return params, missing


def _extract_roi_params(query):
    params, missing = {}, []
    amounts = _currency_amounts(query) or _bare_amounts(query)
    if len(amounts) >= 1:
        params["initial_investment"] = amounts[0]
    else:
        missing.append("initial investment amount")
    if len(amounts) >= 2:
        params["final_value"] = amounts[1]
    else:
        missing.append("final/current value amount")
    years = _years_value(query)
    if years is not None:
        params["time_years"] = years
    return params, missing


def _extract_portfolio_params(query):
    params, missing = {}, []
    amount = _first_amount(query)
    if amount is None:
        missing.append("investment amount (e.g. $50,000)")
    else:
        params["investment_amount"] = amount
    lower = query.lower()
    risk = "moderate"  # stated default when the user does not specify
    for candidate in ("conservative", "conservativ", "moderate", "aggressive", "aggressiv"):
        if candidate in lower:
            risk = "conservative" if candidate.startswith("conserv") else candidate.rstrip("iv")
            risk = "aggressive" if candidate.startswith("aggress") else risk
            break
    params["risk_level"] = risk
    return params, missing


def _search_first(patterns, query):
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            return _to_float(match.group(1))
    return None


def _extract_retirement_params(query):
    params, missing = {}, []
    current_age = _search_first(
        [r"(\d{1,3})\s*years old", r"(?:age|aged)\s*(\d{1,3})", r"\bi(?:'m| am)\s*(\d{1,3})\b"],
        query,
    )
    retire_age = _search_first(
        [r"retire(?:ment)?(?:\s+at)?(?:\s+age)?\s*(\d{1,3})", r"retiring at\s*(\d{1,3})"],
        query,
    )
    monthly_match = None
    monthly = None
    for pattern in [
        rf"{_NUMBER}\s*(?:per month|/month|a month|monthly)",
        rf"monthly[^0-9$₹]*\$?\s*{_NUMBER}",
    ]:
        monthly_match = re.search(pattern, query, re.IGNORECASE)
        if monthly_match:
            monthly = _to_float(monthly_match.group(1))
            break

    savings = _search_first(
        [
            rf"(?:have|has)\s*(?:\$|₹)\s*{_NUMBER}\s*saved",
            rf"(?:current savings?|savings?|nest egg)\s*(?:of\s*)?(?:\$|₹)?\s*{_NUMBER}",
            rf"saved\s*(?:\$|₹)\s*{_NUMBER}",
        ],
        query,
    )
    if savings is None:
        # Fall back to the first currency amount that is not the monthly one.
        for match in re.finditer(rf"(?:\$|₹)\s*{_NUMBER}", query):
            if monthly_match and match.span(1) == monthly_match.span(1):
                continue
            savings = _to_float(match.group(1))
            break

    percents = _percentages(query)
    expected_return = percents[0] / 100 if percents else None

    for name, value, label in [
        ("current_age", current_age, "your current age"),
        ("retire_age", retire_age, "age you want to retire at"),
        ("current_savings", savings, "current savings amount"),
        ("monthly_contribution", monthly, "monthly contribution amount"),
        ("expected_return", expected_return, "expected annual return (e.g. 7%)"),
    ]:
        if value is None:
            missing.append(label)
        else:
            params[name] = int(value) if name.endswith("age") else value
    return params, missing


def _extract_compare_params(query):
    percents = _percentages(query)
    if len(percents) < 4:
        return {}, [
            "four values in order: investment 1 return %, investment 1 risk %, "
            "investment 2 return %, investment 2 risk % (e.g. 'compare 8.5% return "
            "12% risk vs 10% return 20% risk')"
        ]
    return {
        "investment1_return": percents[0],
        "investment1_risk": percents[1],
        "investment2_return": percents[2],
        "investment2_risk": percents[3],
    }, []


_CALCULATORS = {
    "compound_interest": _extract_compound_params,
    "roi": _extract_roi_params,
    "portfolio_allocation": _extract_portfolio_params,
    "retirement": _extract_retirement_params,
    "compare_investments": _extract_compare_params,
}


def classify_calculator_query(query):
    """Return ``(kind, params, missing)`` for a calculator query.

    ``kind`` is one of ``compound_interest``, ``roi``, ``portfolio_allocation``,
    ``retirement``, ``compare_investments``. ``missing`` lists human-readable
    inputs that could not be found in the query (empty when fully specified).
    """
    lower = query.lower()
    if "compare" in lower or "comparison" in lower:
        kind = "compare_investments"
    elif "roi" in lower or "return on investment" in lower:
        kind = "roi"
    elif "retir" in lower:
        kind = "retirement"
    elif "allocat" in lower or "portfolio" in lower:
        kind = "portfolio_allocation"
    else:
        kind = "compound_interest"
    params, missing = _CALCULATORS[kind](query)
    return kind, params, missing


def _run_calculation(kind, params):
    if kind == "compound_interest":
        return calculate_compound_interest(
            params["principal"],
            params["rate"],
            params["years"],
            params.get("compounds_per_year", 12),
        )
    if kind == "roi":
        return calculate_roi(
            params["initial_investment"],
            params["final_value"],
            params.get("time_years"),
        )
    if kind == "portfolio_allocation":
        return calculate_portfolio_allocation(params["risk_level"], params["investment_amount"])
    if kind == "retirement":
        return calculate_retirement(
            params["current_age"],
            params["retire_age"],
            params["current_savings"],
            params["monthly_contribution"],
            params["expected_return"],
        )
    if kind == "compare_investments":
        return compare_investments(
            params["investment1_return"],
            params["investment1_risk"],
            params["investment2_return"],
            params["investment2_risk"],
        )
    raise ValueError(f"Unknown calculation type: {kind!r}")


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

TEACHING_PROMPT = """You are a friendly investment education specialist.
Explain investment concepts clearly and simply, with examples or analogies. Topics include:
- Stocks, bonds, ETFs, mutual funds, index funds
- Diversification and risk management
- Investment strategies (value, growth, dividend investing)
- Dollar-cost averaging and compound interest
- 401(k), IRA, and other tax-advantaged accounts

Keep explanations encouraging and easy to grasp. You provide education only:
do not give personalised financial advice, and never promise guaranteed returns."""

CALCULATOR_PROMPT = """You are a financial calculator expert.
A deterministic calculator has produced the result below from the user's own numbers.
Explain what the numbers mean, note the assumptions, and mention practical
considerations (taxes, inflation, fees) where relevant. Do not invent different
numbers, and never promise guaranteed returns."""

NEWS_PROMPT = """You are a market news analyst.
Summarise and explain only the market data/headlines provided to you, in the
context of the user's question. If the data says it is unavailable, tell the
user so plainly instead of inventing figures. Distinguish short-term noise
from longer trends. Inform, do not predict prices or give trading advice."""

# ---------------------------------------------------------------------------
# Real market data: NewsAPI headlines + optional yfinance (graceful fallback)
# ---------------------------------------------------------------------------


def fetch_market_news(query="stock market", max_articles=5, api_key=None, timeout=5):
    """Fetch recent headlines about ``query`` from NewsAPI.

    Returns a formatted string, or ``None`` when no API key is configured or
    the request fails for any reason (including a missing ``requests``).
    """
    key = NEWS_API_KEY if api_key is None else api_key
    if not key:
        return None
    try:
        import requests
    except ImportError:
        logger.warning("requests is not installed; cannot fetch news")
        return None

    try:
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "sortBy": "publishedAt",
                "language": "en",
                "pageSize": max_articles,
                "apiKey": key,
            },
            timeout=timeout,
        )
        if response.status_code != 200:
            logger.warning("NewsAPI returned HTTP %s", response.status_code)
            return None
        data = response.json()
    except Exception as exc:  # network errors, bad JSON, timeouts...
        logger.warning("News fetch failed: %s", exc)
        return None

    if data.get("status") != "ok":
        return None
    lines = [f"Latest headlines for '{query}':"]
    for article in data.get("articles", [])[:max_articles]:
        title = article.get("title")
        if not title:
            continue
        source = (article.get("source") or {}).get("name", "Unknown source")
        description = (article.get("description") or "").strip()
        line = f"• {title} ({source})"
        if description:
            line += f" — {description[:200]}"
        lines.append(line)
    return "\n".join(lines) if len(lines) > 1 else None


def get_market_summary():
    """Major-index summary via yfinance if installed, else an explanatory note."""
    try:
        import yfinance as yf
    except ImportError:
        return (
            "Real-time index data is unavailable because the optional "
            "'yfinance' package is not installed (pip install yfinance)."
        )
    indices = {"S&P 500": "^GSPC", "Dow Jones": "^DJI", "Nasdaq": "^IXIC", "Russell 2000": "^RUT"}
    lines = ["Market summary (Yahoo Finance):"]
    for name, ticker in indices.items():
        try:
            info = yf.Ticker(ticker).info or {}
            price = info.get("regularMarketPrice") or info.get("currentPrice")
            prev_close = info.get("previousClose") or price
            if price and prev_close:
                change_pct = (price - prev_close) / prev_close * 100
                lines.append(f"• {name}: {price:,.2f} ({change_pct:+.2f}%)")
            else:
                lines.append(f"• {name}: data unavailable")
        except Exception as exc:  # one bad ticker must not abort the summary
            logger.warning("Market summary failed for %s: %s", ticker, exc)
            lines.append(f"• {name}: data unavailable")
    return "\n".join(lines)


def get_stock_info(ticker):
    """Basic quote/valuation info for one ticker via yfinance if installed."""
    ticker = str(ticker or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", ticker):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    try:
        import yfinance as yf
    except ImportError:
        return (
            f"Stock data for {ticker} is unavailable because the optional "
            "'yfinance' package is not installed (pip install yfinance)."
        )
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        raise ValueError(f"Could not fetch data for ticker {ticker}: {exc}") from exc
    if not info:
        raise ValueError(f"No data found for ticker {ticker}; check the symbol")
    company = info.get("longName") or info.get("shortName") or ticker
    price = info.get("regularMarketPrice") or info.get("currentPrice")
    lines = [f"{ticker} — {company}"]
    if info.get("sector"):
        lines.append(f"Sector: {info['sector']}")
    if price:
        lines.append(f"Price: ${price:,.2f}")
    if info.get("marketCap"):
        lines.append(f"Market cap: ${info['marketCap']:,}")
    if info.get("trailingPE"):
        lines.append(f"P/E ratio: {info['trailingPE']:.1f}")
    if info.get("dividendYield"):
        lines.append(f"Dividend yield: {info['dividendYield'] * 100:.2f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compliance: disclaimer on every answer + warning on "guaranteed" claims
# (idea borrowed from the LangGraph compliance-check prototype)
# ---------------------------------------------------------------------------


_NEGATIONS = (" not ", "n't", " no ", "never", "cannot", "can't", "without")


def _makes_guarantee_claim(text):
    """True if a sentence positively promises guaranteed returns.

    Responsible negations ("returns are not guaranteed", "do not offer
    guaranteed returns") must not trigger the warning, so a sentence only
    counts when it mentions a guarantee with no negation present.
    """
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        lower = sentence.lower()
        if "guarantee" in lower and not any(neg in lower for neg in _NEGATIONS):
            return True
    return False


def apply_disclaimer(response):
    """Append the educational-only disclaimer; warn on guaranteed-return claims."""
    text = str(response)
    if _makes_guarantee_claim(text):
        text = (
            "⚠️ Note: investment returns cannot be guaranteed — any claim "
            "otherwise should be treated with caution.\n\n"
        ) + text
    if DISCLAIMER not in text:
        text = f"{text.rstrip()}\n\n{DISCLAIMER}"
    return text


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

_CALC_KEYWORDS = [
    "calculate", "compute", "how much", "project", "roi",
    "return on investment", "compound interest", "retirement", "retire",
    "portfolio allocation", "allocat", "compare",
]
_NEWS_STRONG_KEYWORDS = ["news", "latest", "today", "headline"]
_NEWS_WEAK_KEYWORDS = ["market", "stock", "nasdaq", "dow", "s&p", "index", "indices"]
_TEACHING_STARTERS = [
    "what is", "what's", "what are", "explain", "how does", "how do",
    "define", "difference between", "teach me", "learn",
]
_TICKER_STOPWORDS = {"I", "AI", "US", "USA", "IPO", "API", "FAQ", "GDP", "FED"}


class SimpleFinancialAgent:
    """Routes queries to teaching / calculator / news specialists.

    Args:
        api_key: Google API key. Defaults to the ``GOOGLE_API_KEY`` env var.
        model: Gemini model name (defaults to ``GEMINI_MODEL`` env var).
        temperature: LLM temperature.
        llm: injectable chat model with ``.invoke(messages)`` — used by tests
            so no key or network is needed.
    """

    def __init__(self, api_key=None, model=None, temperature=0.7, llm=None):
        if llm is not None:
            self.llm = llm
        else:
            key = api_key if api_key is not None else os.environ.get("GOOGLE_API_KEY", GOOGLE_API_KEY)
            if not key:
                raise ValueError(
                    "GOOGLE_API_KEY is not set. Pass api_key=... or set the "
                    "GOOGLE_API_KEY environment variable "
                    "(get a key at https://aistudio.google.com/app/apikey)."
                )
            self.llm = _create_llm(key, model or DEFAULT_MODEL, temperature)
        self.conversation_history = []

    # -- routing ------------------------------------------------------------

    def route_query(self, query):
        """Decide which specialist handles ``query``.

        Calculation keywords win first. Strong news signals (news/latest/
        today/headlines) beat teaching starters, so "What is diversification?"
        is teaching while "latest stock news" and "market today" are news.
        """
        lower = query.lower()
        if any(keyword in lower for keyword in _CALC_KEYWORDS):
            return "calculator"
        if any(keyword in lower for keyword in _NEWS_STRONG_KEYWORDS):
            return "news"
        if any(lower.startswith(starter) for starter in _TEACHING_STARTERS):
            return "teaching"
        if any(keyword in lower for keyword in _NEWS_WEAK_KEYWORDS):
            return "news"
        return "teaching"

    # -- specialists ---------------------------------------------------------

    def teaching_agent(self, query):
        messages = [
            SystemMessage(content=TEACHING_PROMPT),
            *self.conversation_history,
            HumanMessage(content=query),
        ]
        return _content_to_text(self.llm.invoke(messages).content)

    def calculator_agent(self, query):
        kind, params, missing = classify_calculator_query(query)
        if missing:
            needed = "; ".join(missing)
            return (
                "I can calculate that, but I need a bit more information. "
                f"Please provide: {needed}."
            )
        try:
            result = _run_calculation(kind, params)
        except ValueError as exc:
            return f"I couldn't run that calculation: {exc}"
        messages = [
            SystemMessage(content=CALCULATOR_PROMPT),
            *self.conversation_history,
            HumanMessage(
                content=f"The user asked: {query}\n\nCalculation result:\n{result}\n\nExplain this result."
            ),
        ]
        explanation = _content_to_text(self.llm.invoke(messages).content)
        return f"{result}\n\n{explanation}"

    def news_agent(self, query):
        lower = query.lower()
        data_parts = []

        if any(word in lower for word in ("summary", "indices", "index", "market today")):
            data_parts.append(get_market_summary())

        ticker_match = [
            token
            for token in re.findall(r"\b[A-Z]{2,5}\b", query)
            if token not in _TICKER_STOPWORDS
        ]
        if ticker_match and any(word in lower for word in ("price", "info", "share", "stock", "ticker")):
            try:
                data_parts.append(get_stock_info(ticker_match[0]))
            except ValueError as exc:
                data_parts.append(f"Stock info unavailable: {exc}")

        headlines = fetch_market_news(query=query)
        if headlines:
            data_parts.append(headlines)

        market_data = "\n\n".join(data_parts) if data_parts else (
            "Market data is currently unavailable (no NEWS_API_KEY configured "
            "and/or yfinance not installed, or the news request failed)."
        )
        messages = [
            SystemMessage(content=NEWS_PROMPT),
            *self.conversation_history,
            HumanMessage(content=f"User query: {query}\n\nMarket/News data:\n{market_data}\n\nProvide insights."),
        ]
        return _content_to_text(self.llm.invoke(messages).content)

    # -- entry point ----------------------------------------------------------

    def process_query(self, query):
        """Route, answer, record history (capped), and attach the disclaimer."""
        if not query or not str(query).strip():
            raise ValueError("query must be a non-empty string")
        query = str(query)
        agent_type = self.route_query(query)
        logger.info("Routing query to %s agent", agent_type)

        if agent_type == "teaching":
            response = self.teaching_agent(query)
        elif agent_type == "calculator":
            response = self.calculator_agent(query)
        else:
            response = self.news_agent(query)

        response = apply_disclaimer(response)
        self.conversation_history.append(HumanMessage(content=query))
        self.conversation_history.append(AIMessage(content=response))
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        return response


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    print("\n" + "=" * 70)
    print("Financial Advisor")
    print("=" * 70)
    print("Type 'quit' to exit\n")

    api_key = os.environ.get("GOOGLE_API_KEY", GOOGLE_API_KEY)
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set in your environment.")
        print("  export GOOGLE_API_KEY=\"your-key\"   # get one: https://aistudio.google.com/app/apikey")
        print("Optionally set NEWS_API_KEY for real headlines (https://newsapi.org).")
        return

    try:
        agent = SimpleFinancialAgent(api_key)
        print("Ask me anything related to finance\n")
    except Exception as exc:
        print(f"Error initializing agent: {exc}\n")
        return

    while True:
        try:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["quit", "exit", "bye"]:
                print("\nThanks for using the Financial Assistant!\n")
                break
            response = agent.process_query(user_input)
            print(f"\n{response}\n")
        except KeyboardInterrupt:
            print("\nThank you for using the Financial Assistant!\n")
            break
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
