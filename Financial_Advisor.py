"""AgenticAI - Financial Advisor (main project file).

A small multi-agent financial assistant with three specialists:

1. TEACHING   - explains investment concepts (LLM only)
2. CALCULATOR - deterministic Python calculations (compound interest, ROI,
                portfolio allocation, retirement projection, investment
                comparison) with an LLM explanation on top
3. NEWS       - summarises real headlines from NewsAPI and, when the optional
                ``yfinance`` package is installed, real market/stock data

When the model supports tool calling, it plans multi-step work itself:
it chooses typed tools (``TOOL_SCHEMAS``), Python executes and validates
them, a verification gate rejects unsupported claims, and progress steps
are recorded for the CLI/UI. The specialists above remain as the
deterministic fallback.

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

import json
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
    "TOOL_SCHEMAS",
    "execute_tool",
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
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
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

    class ToolMessage(_Message):
        def __init__(self, content="", tool_call_id=None, name=None, status=None, **kwargs):
            super().__init__(content)
            self.tool_call_id = tool_call_id
            self.name = name
            self.status = status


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

TOOL_AGENT_PROMPT = """You are a financial assistant with typed tools. Work step by step:

1. Understand the user's goal and decide which tool(s) it needs. Questions can
   need several steps: use one tool, read its result, then call another tool
   if needed (for example a calculation followed by a news lookup).
2. For any calculation, market/news, or stock question you MUST call the
   matching tool. Never compute figures or headlines yourself.
3. Only supply tool arguments the user actually provided (in this message or
   clearly in the conversation history). Never invent or guess values —
   tool arguments are checked against what the user said, and invented
   values are rejected. If a required value is missing, reply asking the
   user for exactly that value instead of calling the tool.
4. Base your final answer only on tool results returned to you. Explain what
   the numbers mean, state assumptions, and if a tool result says data is
   unavailable, say so plainly.
5. Education only: no personalised financial advice, no price predictions,
   and never promise guaranteed returns."""

# ---------------------------------------------------------------------------
# Typed tools (item 1) + validated execution (items 2-3)
# The model chooses among these; sizing/calculation/news still happen in
# deterministic Python. Schemas use the OpenAI-style function format that
# LangChain's bind_tools() accepts.
# ---------------------------------------------------------------------------


def _tool_schema(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _num(description):
    return {"type": "number", "description": description}


def _int(description):
    return {"type": "integer", "description": description}


def _str(description, **extra):
    return {"type": "string", "description": description, **extra}


TOOL_SCHEMAS = [
    _tool_schema(
        "compound_interest",
        "Calculate compound interest growth. Rate is a decimal (0.07 = 7%).",
        {
            "principal": _num("Initial amount invested"),
            "rate": _num("Annual rate as a decimal, e.g. 0.07 for 7%"),
            "years": _num("Time period in years"),
            "compounds_per_year": _int("Compounding frequency per year (12=monthly, 1=annually); default 12"),
        },
        ["principal", "rate", "years"],
    ),
    _tool_schema(
        "roi",
        "Calculate ROI (total, and annualised when time_years is given).",
        {
            "initial_investment": _num("Initial amount invested"),
            "final_value": _num("Current/final value"),
            "time_years": _num("Holding period in years (optional)"),
        },
        ["initial_investment", "final_value"],
    ),
    _tool_schema(
        "portfolio_allocation",
        "Recommend a Stocks/Bonds/Cash allocation for a risk level and amount.",
        {
            "risk_level": _str(
                "Risk profile", enum=["conservative", "moderate", "aggressive"]
            ),
            "investment_amount": _num("Total amount to allocate"),
        },
        ["risk_level", "investment_amount"],
    ),
    _tool_schema(
        "retirement",
        "Project retirement savings from current age/savings and monthly contributions.",
        {
            "current_age": _int("Current age in years"),
            "retire_age": _int("Target retirement age"),
            "current_savings": _num("Current retirement savings"),
            "monthly_contribution": _num("Monthly contribution amount"),
            "expected_return": _num("Expected annual return as a decimal, e.g. 0.07"),
        },
        ["current_age", "retire_age", "current_savings", "monthly_contribution", "expected_return"],
    ),
    _tool_schema(
        "compare_investments",
        "Compare two investments by Sharpe ratio (return per unit of risk, %).",
        {
            "investment1_return": _num("Investment 1 expected return %"),
            "investment1_risk": _num("Investment 1 risk (std dev) %"),
            "investment2_return": _num("Investment 2 expected return %"),
            "investment2_risk": _num("Investment 2 risk (std dev) %"),
        },
        ["investment1_return", "investment1_risk", "investment2_return", "investment2_risk"],
    ),
    _tool_schema(
        "market_news",
        "Fetch recent financial news headlines about a query topic.",
        {
            "query": _str("News topic, e.g. 'stock market' or a company name"),
            "max_articles": _int("Maximum articles to return (default 5)"),
        },
        ["query"],
    ),
    _tool_schema(
        "market_summary",
        "Get a summary of major market indices via Yahoo Finance (if available).",
        {},
        [],
    ),
    _tool_schema(
        "stock_info",
        "Get price/valuation info for one stock ticker via Yahoo Finance (if available).",
        {"ticker": _str("Ticker symbol, e.g. AAPL")},
        ["ticker"],
    ),
]

TOOL_SCHEMAS_BY_NAME = {t["function"]["name"]: t["function"] for t in TOOL_SCHEMAS}

_TOOL_LABELS = {
    "compound_interest": "Calculating compound interest",
    "roi": "Calculating ROI",
    "portfolio_allocation": "Working out your portfolio allocation",
    "retirement": "Projecting your retirement savings",
    "compare_investments": "Comparing the investments (risk-adjusted)",
    "market_news": "Fetching latest market news",
    "market_summary": "Fetching the market summary",
    "stock_info": "Looking up the stock information",
}


def _tool_label(name, args=None):
    if name == "stock_info" and isinstance(args, dict) and args.get("ticker"):
        return f"Looking up {str(args['ticker']).upper()} stock info"
    return _TOOL_LABELS.get(name, f"Running {name}")


def _validate_tool_args(name, args):
    """Return a list of human-readable problems with typed tool arguments."""
    function = TOOL_SCHEMAS_BY_NAME.get(name)
    if function is None:
        return [f"unknown tool '{name}'"]
    params = function["parameters"]
    properties = params["properties"]
    problems = []
    for field in params.get("required", []):
        value = args.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"missing required parameter '{field}'")
    for field, value in args.items():
        spec = properties.get(field)
        if spec is None or value is None:
            continue
        ftype = spec.get("type")
        if ftype == "string":
            if not isinstance(value, str):
                problems.append(f"parameter '{field}' must be a string")
            elif "enum" in spec and value.strip().lower() not in spec["enum"]:
                problems.append(
                    f"parameter '{field}' must be one of {spec['enum']}, got {value!r}"
                )
        elif ftype in ("number", "integer"):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                problems.append(f"parameter '{field}' must be a number")
                continue
            if ftype == "integer" and not float(numeric).is_integer():
                problems.append(f"parameter '{field}' must be an integer")
    return problems


def _coerce_tool_args(name, args):
    properties = TOOL_SCHEMAS_BY_NAME[name]["parameters"]["properties"]
    cleaned = {}
    for field, value in args.items():
        spec = properties.get(field)
        if spec is None:
            continue
        if spec.get("type") == "number":
            cleaned[field] = float(value)
        elif spec.get("type") == "integer":
            cleaned[field] = int(float(value))
        elif spec.get("type") == "string":
            cleaned[field] = str(value).strip()
        else:
            cleaned[field] = value
    if name == "portfolio_allocation" and "risk_level" in cleaned:
        cleaned["risk_level"] = cleaned["risk_level"].lower()
    return cleaned


def execute_tool(name, args):
    """Execute one typed tool call. Never raises; returns a result record:
    ``{"tool", "args", "ok", "output"|"error", "error_kind"?}``.
    """
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            args = None
    if not isinstance(args, dict):
        return {
            "tool": name, "args": {}, "ok": False,
            "error_kind": "invalid_params",
            "error": "tool arguments must be a JSON object",
        }
    problems = _validate_tool_args(name, args)
    if problems:
        kind = "missing_params" if any(p.startswith("missing") for p in problems) else "invalid_params"
        return {
            "tool": name, "args": args, "ok": False,
            "error_kind": kind, "error": "; ".join(problems),
        }
    args = _coerce_tool_args(name, args)
    try:
        if name == "compound_interest":
            output = calculate_compound_interest(
                args["principal"], args["rate"], args["years"],
                args.get("compounds_per_year", 12),
            )
        elif name == "roi":
            output = calculate_roi(
                args["initial_investment"], args["final_value"], args.get("time_years")
            )
        elif name == "portfolio_allocation":
            output = calculate_portfolio_allocation(
                args["risk_level"], args["investment_amount"]
            )
        elif name == "retirement":
            output = calculate_retirement(
                args["current_age"], args["retire_age"], args["current_savings"],
                args["monthly_contribution"], args["expected_return"],
            )
        elif name == "compare_investments":
            output = compare_investments(
                args["investment1_return"], args["investment1_risk"],
                args["investment2_return"], args["investment2_risk"],
            )
        elif name == "market_news":
            output = fetch_market_news(
                query=args.get("query", "stock market"),
                max_articles=int(args.get("max_articles", 5)),
            )
            if not output:
                return {
                    "tool": name, "args": args, "ok": False,
                    "error_kind": "unavailable",
                    "error": "news headlines are unavailable (no NEWS_API_KEY or request failed)",
                    "output": "Market news is currently unavailable.",
                }
        elif name == "market_summary":
            output = get_market_summary()
            if "unavailable" in output.lower():
                return {
                    "tool": name, "args": args, "ok": False,
                    "error_kind": "unavailable",
                    "error": "market summary unavailable (yfinance not installed)",
                    "output": output,
                }
        elif name == "stock_info":
            output = get_stock_info(args["ticker"])
            if "unavailable" in output.lower():
                return {
                    "tool": name, "args": args, "ok": False,
                    "error_kind": "unavailable",
                    "error": "stock data unavailable (yfinance not installed)",
                    "output": output,
                }
        else:  # pragma: no cover - validated above
            return {
                "tool": name, "args": args, "ok": False,
                "error_kind": "invalid_params", "error": f"unknown tool '{name}'",
            }
    except ValueError as exc:
        return {
            "tool": name, "args": args, "ok": False,
            "error_kind": "invalid_params", "error": str(exc),
        }
    except Exception as exc:  # tool failures must never crash the agent loop
        logger.warning("Tool %s failed: %s", name, exc)
        return {
            "tool": name, "args": args, "ok": False,
            "error_kind": "execution_error", "error": str(exc),
        }
    return {"tool": name, "args": args, "ok": True, "output": str(output)}


def _verify_tool_outcome(final_text, records):
    """Verify-and-retry gate (item 3): never let the final answer claim
    results the tools did not produce.

    - Missing/invalid tool inputs -> replace the answer with a clarification
      asking for exactly what is needed (the model had its retry round via
      the tool error message; if it hallucinated anyway, we override).
    - A tool that ran but returned no usable output -> templated summary.
    - Unavailable external data -> ensure the answer says so plainly.
    """
    input_failures = [
        r for r in records
        if not r["ok"] and r.get("error_kind") in ("missing_params", "invalid_params")
    ]
    if input_failures:
        tools = ", ".join(sorted({r["tool"] for r in input_failures}))
        details = "; ".join(r["error"] for r in input_failures)
        return (
            f"I need a bit more information before I can run {tools}: {details}. "
            "Please provide the missing value(s) and I'll run it right away."
        )
    if not final_text or not final_text.strip():
        outputs = [r["output"] for r in records if r["ok"] and r.get("output")]
        if outputs:
            return "\n\n".join(outputs)
        unavailable = [r for r in records if not r["ok"]]
        if unavailable:
            return "I couldn't complete that: " + "; ".join(r["error"] for r in unavailable)
    unavailable_failures = [
        r for r in records if not r["ok"] and r.get("error_kind") == "unavailable"
    ]
    if unavailable_failures and not any(
        word in final_text.lower()
        for word in ("unavailable", "could not", "couldn't", "not available", "unable")
    ):
        tools = ", ".join(sorted({r["tool"] for r in unavailable_failures}))
        final_text = f"{final_text.rstrip()}\n\nNote: live data from {tools} was unavailable."

    # Calculator figures must actually reach the user: if the reply does not
    # quote the amounts the calculator produced, append the verified block
    # instead of trusting a vague paraphrase.
    calc_tools = {"compound_interest", "roi", "portfolio_allocation", "retirement", "compare_investments"}
    missing_blocks = []
    for record in records:
        if not record["ok"] or record["tool"] not in calc_tools or not record.get("output"):
            continue
        output = record["output"].strip()
        amounts = re.findall(r"\$[\d,]+(?:\.\d+)?", output)
        quoted = all(amount in final_text for amount in amounts) if amounts else output in final_text
        if not quoted:
            missing_blocks.append(output)
    if missing_blocks:
        final_text = f"{final_text.rstrip()}\n\nCalculation result:\n" + "\n\n".join(missing_blocks)
    return final_text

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
        # Human-readable progress steps of the most recent query (item 5);
        # surfaced to the CLI and the web UI via process_query_detailed().
        self.last_steps = []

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
        self.last_steps = ["Explaining the concept"]
        messages = [
            SystemMessage(content=TEACHING_PROMPT),
            *self.conversation_history,
            HumanMessage(content=query),
        ]
        return _content_to_text(self.llm.invoke(messages).content)

    def calculator_agent(self, query):
        kind, params, missing = classify_calculator_query(query)
        if missing:
            self.last_steps = ["Checking which calculation this needs", "Asking for the missing values"]
            needed = "; ".join(missing)
            return (
                "I can calculate that, but I need a bit more information. "
                f"Please provide: {needed}."
            )
        try:
            result = _run_calculation(kind, params)
        except ValueError as exc:
            self.last_steps = ["Checking which calculation this needs", "Running the calculation"]
            return f"I couldn't run that calculation: {exc}"
        self.last_steps = [
            "Extracting the values from your message",
            _tool_label(
                {
                    "compound_interest": "compound_interest",
                    "roi": "roi",
                    "portfolio_allocation": "portfolio_allocation",
                    "retirement": "retirement",
                    "compare_investments": "compare_investments",
                }[kind],
                params,
            ),
            "Verifying the calculation result",
            "Explaining the result",
        ]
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
        self.last_steps = ["Fetching the latest market data", "Summarising what it means"]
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

    # -- specialists (deterministic fallback path) ----------------------------

    def _run_specialist(self, query):
        """Original keyword-routed specialists; also the fallback when the
        model/tool loop is unavailable or produces no tool calls for a
        calculation/news question (which must never be answered from thin air)."""
        agent_type = self.route_query(query)
        logger.info("Routing query to %s agent", agent_type)
        if agent_type == "teaching":
            return self.teaching_agent(query)
        if agent_type == "calculator":
            return self.calculator_agent(query)
        return self.news_agent(query)

    # -- typed tool-calling loop (items 1-3) -----------------------------------

    # Structural constants a model may supply without the user stating them
    # as a number (compounding frequencies; article counts are presentational).
    _GROUNDING_EXEMPTIONS = {
        "compounds_per_year": {1.0, 4.0, 12.0, 52.0, 365.0},
        "max_articles": None,  # any value allowed
    }

    @classmethod
    def _grounded_numbers(cls, messages):
        """Numbers the user (or prior conversation) actually supplied.

        Includes each token as written and as a decimal fraction, so a
        user saying "7%" grounds both 7 and 0.07.
        """
        allowed = set()
        for message in messages:
            if isinstance(message, SystemMessage):
                continue
            content = getattr(message, "content", "")
            if not isinstance(content, str):
                content = _content_to_text(content)
            for token in re.findall(r"\d[\d,]*(?:\.\d+)?", content):
                value = float(token.replace(",", ""))
                allowed.add(value)
                allowed.add(round(value / 100, 10))
        return allowed

    def _ungrounded_params(self, name, args, allowed_numbers):
        """Numeric tool arguments whose values appear nowhere in what
        the user said — i.e. the model invented them."""
        function = TOOL_SCHEMAS_BY_NAME.get(name)
        if function is None:
            return []
        ungrounded = []
        for field, value in args.items():
            spec = function["parameters"]["properties"].get(field)
            if spec is None or spec.get("type") not in ("number", "integer"):
                continue
            if field in self._GROUNDING_EXEMPTIONS:
                exempt_values = self._GROUNDING_EXEMPTIONS[field]
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if exempt_values is None or numeric in exempt_values:
                    continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not any(abs(numeric - allowed) < 1e-9 for allowed in allowed_numbers):
                ungrounded.append(field)
        return ungrounded

    @staticmethod
    def _extract_tool_calls(response):
        calls = getattr(response, "tool_calls", None)
        if calls:
            return list(calls)
        # Some providers only populate additional_kwargs.
        raw = (getattr(response, "additional_kwargs", None) or {}).get("tool_calls") or []
        extracted = []
        for item in raw:
            function = item.get("function") or {}
            args = function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (TypeError, ValueError):
                    args = {}
            extracted.append({
                "name": function.get("name") or item.get("name"),
                "args": args or {},
                "id": item.get("id"),
            })
        return extracted

    def _run_tool_agent(self, query, max_steps=4):
        """Let the model plan and call typed tools in multiple steps.

        Returns the verified final text, or ``None`` when this path should
        not be used (no ``bind_tools`` support, or the model answered a
        calculation/news question without calling any tool).
        """
        bind_tools = getattr(self.llm, "bind_tools", None)
        if not callable(bind_tools):
            return None
        try:
            bound_llm = bind_tools(TOOL_SCHEMAS)
        except Exception as exc:  # provider/version differences
            logger.warning("bind_tools unavailable (%s); using specialists", exc)
            return None

        messages = [
            SystemMessage(content=TOOL_AGENT_PROMPT),
            *self.conversation_history,
            HumanMessage(content=query),
        ]
        allowed_numbers = self._grounded_numbers(messages)
        records = []
        response = None
        for _ in range(max_steps):
            response = bound_llm.invoke(messages)
            tool_calls = self._extract_tool_calls(response)
            if not tool_calls:
                break
            messages.append(response)
            for call in tool_calls:
                name = call.get("name")
                args = call.get("args") or {}
                self.last_steps.append(_tool_label(name, args))
                ungrounded = self._ungrounded_params(name, args, allowed_numbers)
                if ungrounded:
                    # The model invented values the user never gave (e.g. an
                    # "illustrative" $500/month). Reject before execution;
                    # verification turns this into a clarification request.
                    record = {
                        "tool": name, "args": args, "ok": False,
                        "error_kind": "invalid_params",
                        "error": (
                            "parameter(s) "
                            + ", ".join(f"'{field}'" for field in ungrounded)
                            + " were not provided by the user; do not invent values"
                        ),
                    }
                else:
                    record = execute_tool(name, args)
                records.append(record)
                messages.append(
                    ToolMessage(
                        content=json.dumps(record),
                        tool_call_id=call.get("id"),
                        name=name,
                    )
                )
        else:
            # Loop exhausted while the model still wants to call tools:
            # verify whatever we have rather than spinning forever.
            logger.warning("Tool loop hit max_steps=%s for query %r", max_steps, query)

        final_text = _content_to_text(response.content) if response is not None else ""
        if not records and self.route_query(query) != "teaching":
            # Calculation/news questions must go through tools (or the
            # deterministic specialists) — never accept unsupported claims.
            logger.info("Model made no tool calls for %s query; falling back", self.route_query(query))
            return None
        if records:
            self.last_steps.append("Verifying the tool results")
        elif self.route_query(query) == "teaching":
            self.last_steps = ["Explaining the concept"]
        return _verify_tool_outcome(final_text, records)

    # -- entry point ----------------------------------------------------------

    def process_query_detailed(self, query):
        """Answer a query and return ``{"response": str, "steps": [str]}``.

        ``steps`` are the human-readable progress lines (item 5) shown by
        the CLI/UI. History is recorded (capped) and the educational
        disclaimer is attached, exactly as in :meth:`process_query`.
        """
        if not query or not str(query).strip():
            raise ValueError("query must be a non-empty string")
        query = str(query)
        self.last_steps = []

        response = None
        try:
            response = self._run_tool_agent(query)
        except Exception as exc:  # any provider hiccup -> deterministic path
            logger.warning("Tool-calling agent failed (%s); using specialists", exc)
            response = None
        if response is None:
            response = self._run_specialist(query)

        response = apply_disclaimer(response)
        self.conversation_history.append(HumanMessage(content=query))
        self.conversation_history.append(AIMessage(content=response))
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        return {"response": response, "steps": list(self.last_steps)}

    def process_query(self, query):
        """Route, answer, record history (capped), and attach the disclaimer."""
        return self.process_query_detailed(query)["response"]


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
            result = agent.process_query_detailed(user_input)
            for step in result.get("steps", []):
                print(f"  · {step}")
            print(f"\n{result['response']}\n")
        except KeyboardInterrupt:
            print("\nThank you for using the Financial Assistant!\n")
            break
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
