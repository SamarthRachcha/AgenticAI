"""Tests for Financial_Advisor (stdlib unittest, no API key / network needed).

Run from the AgenticAI repo root:
    python -m unittest discover -s tests -v
"""

import sys
import types
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import Financial_Advisor as fa


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Records every call; returns canned content (or a callable of messages)."""

    def __init__(self, content="fake explanation"):
        self.content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        content = self.content(messages) if callable(self.content) else self.content
        return FakeResponse(content)


def make_agent(content="fake explanation"):
    llm = FakeLLM(content)
    return fa.SimpleFinancialAgent(llm=llm), llm


class TestPureCalculators(unittest.TestCase):
    def test_compound_interest_uses_given_values(self):
        out = fa.calculate_compound_interest(5000, 0.06, 5)
        # 5000 * 1.005^60 = 6748.50 (monthly compounding)
        self.assertIn("$6,744.25", out)
        self.assertIn("$5,000.00", out)

    def test_compound_interest_annual_compounding(self):
        out = fa.calculate_compound_interest(5000, 0.06, 5, compounds_per_year=1)
        self.assertIn("$6,691.13", out)  # 5000 * 1.06^5

    def test_compound_interest_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            fa.calculate_compound_interest(0, 0.07, 10)
        with self.assertRaises(ValueError):
            fa.calculate_compound_interest(1000, 0.07, -1)

    def test_roi_with_annualized_return(self):
        out = fa.calculate_roi(2500, 4000, 4)
        self.assertIn("+60.00%", out)  # total return
        self.assertIn("Profit/Loss:", out)
        self.assertIn("Annualized", out)

    def test_roi_rejects_zero_initial(self):
        with self.assertRaises(ValueError):
            fa.calculate_roi(0, 100)

    def test_retirement_zero_return_rate_does_not_crash(self):
        out = fa.calculate_retirement(30, 65, 10000, 500, 0)
        # 10000 + 500 * 12 * 35 = 220000, no growth
        self.assertIn("$220,000", out)

    def test_retirement_rejects_retire_before_current_age(self):
        with self.assertRaises(ValueError):
            fa.calculate_retirement(65, 30, 10000, 500, 0.07)

    def test_portfolio_allocation_describes_and_validates(self):
        out = fa.calculate_portfolio_allocation("conservative", 20000)
        self.assertIn("Stocks: 30%", out)
        self.assertIn("$6,000", out)
        with self.assertRaises(ValueError):
            fa.calculate_portfolio_allocation("yolo", 20000)
        with self.assertRaises(ValueError):
            fa.calculate_portfolio_allocation("moderate", -5)

    def test_compare_investments_sharpe(self):
        out = fa.compare_investments(8.5, 12, 10, 20)
        self.assertIn("Sharpe", out)
        self.assertIn("Investment 1", out)
        with self.assertRaises(ValueError):
            fa.compare_investments(8.5, 0, 10, 20)


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.agent, _ = make_agent()

    def test_calculator_queries(self):
        self.assertEqual(
            self.agent.route_query("calculate compound interest on $10,000 at 7% for 10 years"),
            "calculator",
        )
        self.assertEqual(self.agent.route_query("what is my ROI?"), "calculator")

    def test_what_is_stock_market_is_teaching_not_news(self):
        self.assertEqual(self.agent.route_query("What is a stock?"), "teaching")
        self.assertEqual(self.agent.route_query("Explain diversification"), "teaching")
        self.assertEqual(self.agent.route_query("What is the stock market?"), "teaching")

    def test_news_queries(self):
        self.assertEqual(self.agent.route_query("latest news on Apple stock"), "news")
        self.assertEqual(self.agent.route_query("how is the market doing today?"), "news")


class TestParamExtraction(unittest.TestCase):
    def test_compound_params_from_sentence(self):
        kind, params, missing = fa.classify_calculator_query(
            "calculate compound interest on $10,000 at 7% for 10 years"
        )
        self.assertEqual(kind, "compound_interest")
        self.assertEqual(missing, [])
        self.assertEqual(params["principal"], 10000)
        self.assertAlmostEqual(params["rate"], 0.07)
        self.assertEqual(params["years"], 10)

    def test_compound_annually_detected(self):
        _, params, _ = fa.classify_calculator_query(
            "compound interest on 5000 at 6% for 5 years compounded annually"
        )
        self.assertEqual(params["compounds_per_year"], 1)

    def test_roi_params(self):
        kind, params, missing = fa.classify_calculator_query(
            "ROI if I invested $2,500 and now have $4,000 over 4 years"
        )
        self.assertEqual(kind, "roi")
        self.assertEqual(params["initial_investment"], 2500)
        self.assertEqual(params["final_value"], 4000)

    def test_portfolio_params(self):
        kind, params, missing = fa.classify_calculator_query(
            "portfolio allocation for $50,000 with moderate risk"
        )
        self.assertEqual(kind, "portfolio_allocation")
        self.assertEqual(params["investment_amount"], 50000)
        self.assertEqual(params["risk_level"], "moderate")

    def test_retirement_params(self):
        kind, params, missing = fa.classify_calculator_query(
            "I am 30 years old, want to retire at 65, have $10,000 saved, "
            "contribute $500 per month, expect 7% return"
        )
        self.assertEqual(kind, "retirement")
        self.assertEqual(missing, [])
        self.assertEqual(params["current_age"], 30)
        self.assertEqual(params["retire_age"], 65)
        self.assertEqual(params["current_savings"], 10000)
        self.assertEqual(params["monthly_contribution"], 500)
        self.assertAlmostEqual(params["expected_return"], 0.07)

    def test_missing_params_are_reported_not_fabricated(self):
        _, _, missing = fa.classify_calculator_query("calculate compound interest")
        self.assertTrue(missing)


class TestCalculatorAgent(unittest.TestCase):
    def test_uses_user_numbers_not_hardcoded(self):
        agent, llm = make_agent("explained")
        out = agent.calculator_agent(
            "calculate compound interest on $5,000 at 6% for 5 years"
        )
        self.assertIn("$5,000.00", out)
        self.assertIn("$6,744.25", out)  # 5000 @6%/5y monthly
        self.assertEqual(len(llm.calls), 1)  # only the explanation call

    def test_missing_info_asks_without_calling_llm(self):
        agent, llm = make_agent()
        out = agent.calculator_agent("calculate compound interest")
        self.assertIn("provide", out.lower())
        self.assertEqual(llm.calls, [])


class TestAgentBehaviour(unittest.TestCase):
    def test_disclaimer_appended(self):
        agent, _ = make_agent("Diversification spreads risk.")
        out = agent.process_query("Explain diversification")
        self.assertIn("educational", out.lower())
        self.assertIn("not financial advice", out.lower())

    def test_guaranteed_returns_get_warning(self):
        agent, _ = make_agent("This fund offers guaranteed returns!")
        out = agent.process_query("explain index funds")
        self.assertIn("cannot be guaranteed", out.lower())

    def test_responsible_not_guaranteed_does_not_warn(self):
        agent, _ = make_agent("Remember: returns are not guaranteed, and markets go down too.")
        out = agent.process_query("explain index funds")
        self.assertNotIn("should be treated with caution", out)
        self.assertIn("not financial advice", out.lower())

    def test_empty_query_rejected(self):
        agent, _ = make_agent()
        with self.assertRaises(ValueError):
            agent.process_query("   ")

    def test_history_capped_at_10(self):
        agent, _ = make_agent("ok")
        for i in range(8):
            agent.process_query(f"question {i}")
        self.assertLessEqual(len(agent.conversation_history), 10)

    def test_calculator_agent_sees_history(self):
        agent, llm = make_agent("ok")
        agent.process_query("Explain diversification")
        llm.calls.clear()
        agent.calculator_agent("calculate compound interest on $1000 at 5% for 2 years")
        contents = [getattr(m, "content", "") for m in llm.calls[0]]
        self.assertTrue(any("Explain diversification" in c for c in contents))

    def test_missing_api_key_raises_clear_error(self):
        with self.assertRaises(ValueError):
            fa.SimpleFinancialAgent(api_key="")


class TestStructuredLLMContent(unittest.TestCase):
    """gemini-3.5-flash-lite returns content blocks, not a plain string."""

    def test_block_list_content_is_flattened(self):
        blocks = [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world", "extras": {"signature": "SECRET-BLOB"}},
        ]
        agent, _ = make_agent(blocks)
        out = agent.teaching_agent("Explain diversification")
        self.assertEqual(out, "Hello world")
        self.assertNotIn("SECRET-BLOB", out)
        self.assertNotIn("[{", out)

    def test_plain_string_content_unchanged(self):
        self.assertEqual(fa._content_to_text("plain"), "plain")


class TestNewsAndMarketData(unittest.TestCase):
    def test_fetch_market_news_without_key_returns_none(self):
        self.assertIsNone(fa.fetch_market_news(api_key=""))

    def test_fetch_market_news_parses_safely_and_times_out(self):
        fake_requests = types.ModuleType("requests")
        seen = {}

        class FakeResp:
            status_code = 200

            def json(self):
                return {
                    "status": "ok",
                    "articles": [
                        {"title": "Markets up", "source": {"name": "Wire"}, "description": "d"},
                        {"title": "No source here"},  # missing source must not crash
                    ],
                }

        def fake_get(url, params=None, timeout=None):
            seen["timeout"] = timeout
            seen["params"] = params
            return FakeResp()

        fake_requests.get = fake_get
        old = sys.modules.get("requests")
        sys.modules["requests"] = fake_requests
        try:
            out = fa.fetch_market_news(query="Apple", api_key="test-key")
        finally:
            if old is not None:
                sys.modules["requests"] = old
            else:
                sys.modules.pop("requests", None)
        self.assertIn("Markets up", out)
        self.assertIn("Wire", out)
        self.assertEqual(seen["timeout"], 5)
        self.assertEqual(seen["params"]["q"], "Apple")

    def test_yfinance_tools_degrade_gracefully_without_yfinance(self):
        # Whether or not yfinance happens to be installed, these must not raise
        # for an empty / invalid ticker.
        with self.assertRaises(ValueError):
            fa.get_stock_info("")
        out = fa.get_market_summary()
        self.assertIsInstance(out, str)
        self.assertTrue(out.strip())


class FakeToolResponse:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeToolLLM:
    """Bindable fake LLM: returns queued responses, records every invoke."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.responses.pop(0)


def make_tool_agent(responses):
    llm = FakeToolLLM(responses)
    return fa.SimpleFinancialAgent(llm=llm), llm


def tool_call(name, args, cid="call_1"):
    return {"name": name, "args": args, "id": cid}


class TestTypedToolCalls(unittest.TestCase):
    def test_model_tool_call_uses_supplied_params(self):
        agent, llm = make_tool_agent([
            FakeToolResponse("", [tool_call("compound_interest", {
                "principal": 5000, "rate": 0.06, "years": 5, "compounds_per_year": 1,
            })]),
            FakeToolResponse("It grows to the final amount shown."),
        ])
        result = agent.process_query_detailed(
            "calculate compound interest on $5,000 at 6% for 5 years compounded annually"
        )
        self.assertIn("$6,691.13", result["response"])
        self.assertTrue(any("compound interest" in s.lower() for s in result["steps"]))
        self.assertTrue(any("verif" in s.lower() for s in result["steps"]))
        # Second invoke must carry the tool result back to the model.
        second_call_text = " ".join(
            str(getattr(m, "content", "")) for m in llm.calls[1]
        )
        self.assertIn("$6,691.13", second_call_text)
        self.assertIsNotNone(llm.bound_tools)

    def test_multi_step_two_tools_sequentially(self):
        agent, llm = make_tool_agent([
            FakeToolResponse("", [tool_call("compound_interest", {
                "principal": 10000, "rate": 0.07, "years": 10,
            }, "c1")]),
            FakeToolResponse("", [tool_call("market_news", {
                "query": "stock market",
            }, "c2")]),
            FakeToolResponse("Combined answer using both results."),
        ])
        with unittest.mock.patch.object(
            fa, "fetch_market_news", return_value="• Markets up (Wire)"
        ):
            result = agent.process_query_detailed(
                "calculate compound interest on $10,000 at 7% for 10 years "
                "and check the latest market news"
            )
        self.assertIn("Combined answer", result["response"])
        joined_steps = " ".join(result["steps"]).lower()
        self.assertIn("compound interest", joined_steps)
        self.assertIn("news", joined_steps)
        self.assertEqual(len(llm.calls), 3)

    def test_missing_param_tool_error_is_verified_not_hallucinated(self):
        agent, _ = make_tool_agent([
            FakeToolResponse("", [tool_call("retirement", {
                "current_age": 30, "retire_age": 65,
                "current_savings": 10000, "expected_return": 0.07,
                # monthly_contribution deliberately missing
            })]),
            FakeToolResponse("You will have $999,999 by retirement."),
        ])
        result = agent.process_query_detailed(
            "I am 30, retire at 65, have $10,000 saved, expect 7% return"
        )
        self.assertNotIn("999,999", result["response"])
        self.assertIn("monthly", result["response"].lower())

    def test_invented_param_is_rejected_by_grounding(self):
        # Live-observed failure: the model invented an "illustrative"
        # $500/month the user never supplied and ran the calculator anyway.
        agent, _ = make_tool_agent([
            FakeToolResponse("", [tool_call("retirement", {
                "current_age": 30, "retire_age": 65,
                "current_savings": 10000, "monthly_contribution": 500,
                "expected_return": 0.07,
            })]),
            FakeToolResponse("Total projected savings: $1,007,293 based on $500/month."),
        ])
        result = agent.process_query_detailed(
            "I am 30 years old and want to retire at 65, I have $10,000 saved "
            "and expect 7% return"
        )
        self.assertNotIn("1,007,293", result["response"])
        self.assertIn("monthly_contribution", result["response"])

    def test_invalid_param_tool_error_asks_for_correction(self):
        agent, _ = make_tool_agent([
            FakeToolResponse("", [tool_call("portfolio_allocation", {
                "risk_level": "yolo", "investment_amount": 50000,
            })]),
            FakeToolResponse("Go with the yolo portfolio, $999,999 strong."),
        ])
        result = agent.process_query_detailed("portfolio allocation $50,000 yolo")
        self.assertNotIn("999,999", result["response"])
        self.assertIn("risk", result["response"].lower())

    def test_no_tool_call_for_calculation_falls_back_to_specialist(self):
        agent, _ = make_tool_agent([
            FakeToolResponse("I calculated it in my head: lots of money."),
            FakeToolResponse("explained by the specialist"),
        ])
        result = agent.process_query_detailed(
            "calculate compound interest on $10,000 at 7% for 10 years"
        )
        self.assertIn("$20,096.61", result["response"])
        self.assertNotIn("in my head", result["response"])

    def test_tool_schemas_are_typed_and_complete(self):
        names = {tool["function"]["name"] for tool in fa.TOOL_SCHEMAS}
        self.assertEqual(names, {
            "compound_interest", "roi", "portfolio_allocation", "retirement",
            "compare_investments", "market_news", "market_summary", "stock_info",
        })
        retirement = next(
            t for t in fa.TOOL_SCHEMAS if t["function"]["name"] == "retirement"
        )
        props = retirement["function"]["parameters"]["properties"]
        self.assertEqual(props["current_age"]["type"], "integer")
        self.assertEqual(props["monthly_contribution"]["type"], "number")


if __name__ == "__main__":
    unittest.main()
