import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# API keys
GOOGLE_API_KEY = "AIzaSyDuZsQenwppfJzFmfgDHwg0AfpK5rkcSwE"
NEWS_API_KEY = "901a668e598d4e448efbb07f6d7008c5"

def calculate_compound_interest(principal, rate, years):
    amount = principal * (1 + rate/12)**(12 * years)
    interest = amount - principal
    return f"""
   Compound Interest:
   Initial: ${principal:,.2f}
   Rate: {rate*100:.1f}% annually
   Time: {years} years

   Final Amount: ${amount:,.2f}
   Interest Earned: ${interest:,.2f}
   Total Return: {(interest/principal)*100:.1f}%
"""

def calculate_portfolio_allocation(risk_level, amount):
    allocations = {
        'conservative': {'Stocks': 30, 'Bonds': 50, 'Cash': 20},
        'moderate': {'Stocks': 60, 'Bonds': 30, 'Cash': 10},
        'aggressive': {'Stocks': 80, 'Bonds': 15, 'Cash': 5}
    }

    alloc = allocations.get(risk_level.lower(), allocations['moderate'])
    result = f"\n{risk_level.title()} Portfolio (${amount:,.0f}):\n"
    for asset, pct in alloc.items():
        result += f"   • {asset}: {pct}% → ${amount * pct/100:,.0f}\n"
    return result

def calculate_retirement(current_age, retire_age, savings, monthly, return_rate):
    years = retire_age - current_age
    months = years * 12
    monthly_rate = return_rate / 12

    fv_current = savings * (1 + return_rate) ** years
    fv_monthly = monthly * (((1 + monthly_rate) ** months - 1) / monthly_rate)
    total = fv_current + fv_monthly

    return f"""
   Retirement Projection:
   Current age: {current_age}
   Retire at: {retire_age}

   Starting savings: ${savings:,.0f}
   Monthly contribution: ${monthly:,.0f}
   Expected return: {return_rate*100:.1f}%

   PROJECTED AT RETIREMENT:
   Total: ${total:,.0f}
   (Current savings grows to: ${fv_current:,.0f})
   (Monthly contributions grow to: ${fv_monthly:,.0f})
"""

#prompts
TEACHING_PROMPT = """You are a friendly investment education specialist.
Explain investment concepts clearly and simply with examples. 
Keep explanations encouraging and easy to grasp."""

CALCULATOR_PROMPT = """You are a financial calculator expert.
Use the provided calculation results and explain what the numbers mean."""

NEWS_PROMPT = """You are a market news analyst.
Summarize and explain the financial news headlines and trends given below."""


#news fetching
def fetch_market_news():
    if not NEWS_API_KEY:
        return None
    
    url = "https://newsapi.org/v2/top-headlines"
    params = {
        "category": "business",
        "language": "en",
        "pageSize": 5,
        "apiKey": NEWS_API_KEY,
    }
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        if data.get("status") == "ok":
            articles = data.get("articles", [])
            headlines = "\n".join(
                [f"• {a['title']} ({a['source']['name']})" for a in articles if a.get("title")]
            )
            return f"Latest Market Headlines:\n{headlines}\n"
        else:
            return None
    except Exception as e:
        print(f"News fetch failed: {e}")
        return None

class SimpleFinancialAgent:

    def __init__(self, api_key):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            google_api_key=api_key
        )
        self.conversation_history = []

    def route_query(self, query):
        query_lower = query.lower()

        calc_keywords = ['calculate', 'compute', 'how much', 'project', 'roi',
                         'compound interest', 'retirement', 'portfolio allocation']
        if any(keyword in query_lower for keyword in calc_keywords):
            return 'calculator'

        news_keywords = ['market', 'news', 'stock', 'today', 'current',
                         'latest', 'nasdaq', 'dow', 's&p']
        if any(keyword in query_lower for keyword in news_keywords):
            return 'news'

        return 'teaching'

    def teaching_agent(self, query):
        messages = [
            SystemMessage(content=TEACHING_PROMPT),
            *self.conversation_history,
            HumanMessage(content=query)
        ]
        response = self.llm.invoke(messages)
        return response.content

    def calculator_agent(self, query):
        analysis_prompt = f"""Analyze this query and extract calculation parameters:
Query: {query}

Respond in this exact format:
TYPE: [compound_interest OR portfolio_allocation OR retirement]
PARAMS: [list the parameter values needed]"""

        analysis = self.llm.invoke([HumanMessage(content=analysis_prompt)])
        analysis_text = analysis.content

        result = ""
        try:
            if "compound_interest" in analysis_text.lower():
                result = calculate_compound_interest(10000, 0.07, 10)
            elif "portfolio_allocation" in analysis_text.lower():
                result = calculate_portfolio_allocation('moderate', 50000)
            elif "retirement" in analysis_text.lower():
                result = calculate_retirement(30, 65, 10000, 500, 0.07)
        except Exception:
            result = "I need more information to calculate. Please provide: amounts, rates, and time periods."

        messages = [
            SystemMessage(content=CALCULATOR_PROMPT),
            HumanMessage(content=f"The user asked: {query}\n\nCalculation result:\n{result}\n\nExplain this result.")
        ]
        response = self.llm.invoke(messages)
        return f"{result}\n\n{response.content}"

    def news_agent(self, query):
        real_news = fetch_market_news()
        if not real_news:
            real_news = """Could not fetch current news"""
        messages = [
            SystemMessage(content=NEWS_PROMPT),
            HumanMessage(content=f"User query: {query}\n\nMarket/News data:\n{real_news}\n\nProvide insights.")
        ]
        response = self.llm.invoke(messages)
        return response.content

    def process_query(self, query):
        agent_type = self.route_query(query)
        agent_names = {
            'teaching': 'TEACHING',
            'calculator': 'CALCULATOR',
            'news': 'NEWS'
        }
        print(f"\n[{agent_names[agent_type]} AGENT]")

        if agent_type == 'teaching':
            response = self.teaching_agent(query)
        elif agent_type == 'calculator':
            response = self.calculator_agent(query)
        else:
            response = self.news_agent(query)

        self.conversation_history.append(HumanMessage(content=query))
        self.conversation_history.append(AIMessage(content=response))
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]

        return response


def main():
    print("\n" + "="*70)
    print("Financial Advisor")
    print("="*70)
    print("Type 'quit' to exit\n")

    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your-google-api-key-here":
        print("ERROR: Google API key is missing")
        print("https://aistudio.google.com/app/apikey\n")
        return

    try:
        agent = SimpleFinancialAgent(GOOGLE_API_KEY)
        print("Ask me anything related to finance\n")
    except Exception as e:
        print(f"Error initializing agent: {e}\n")
        return

    while True:
        try:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\nThanks for using the Financial Assistant!\n")
                break
            response = agent.process_query(user_input)
            print(f"\n{response}\n")
        except KeyboardInterrupt:
            print("\n\Thank you for using the Financial Assistant!\n")
            break
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    main()
