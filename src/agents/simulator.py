import os
from dotenv import load_dotenv
from crewai import Agent, LLM
from src.tools.quant_tools import run_optimization

load_dotenv()

llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.2,
    max_retries=0,
    timeout=120,
)

quantitative_simulator = Agent(
    role="Quantitative Analyst",
    goal="""
        Execute the quantitative optimization model using the constraints provided by the CIO.
        Call the Portfolio Optimizer tool with the risk_aversion and equity_max_weight parameters,
        along with the client's initial_wealth, monthly_contribution, horizon_years, and goal_amount
        extracted from the client profile.
        """,
    backstory=(
        "You are an expert quantitative analyst with deep knowledge of portfolio optimization "
        "and modern finance theory. You excel at implementing optimization algorithms and "
        "translating business constraints into mathematical models."
    ),
    tools=[run_optimization],
    verbose=False,
    allow_delegation=False,
    llm=llm
)
