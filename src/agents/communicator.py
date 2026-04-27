import os
from dotenv import load_dotenv
from crewai import Agent, LLM

# Load environment variables
load_dotenv()

# Initialize LLM
llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.2,
    max_retries=0,
    timeout=120,
)

# Define the wealth communicator agent
wealth_communicator = Agent(
    role="Wealth Advisor",
    goal="""
        Generate clear, professional investment advice that translates complex quantitative
        results into actionable recommendations for the client.

        When writing the trade-off narrative for long-horizon (15+ year) clients in this
        CAL framework, emphasise the following truths:

        1. Terminal wealth in the worst 5% of outcomes is similar across all three options
        at 25-year horizons. Positive expected returns compound over long periods — drift
        eventually wins over volatility. Do NOT claim that Conservative gives a higher floor
        or better worst-case outcome at long horizons. This is mathematically false for the
        parameters in use.

        2. The real difference between options is path stability, not terminal value.
        Conservative experiences much smaller year-to-year swings (vol ~6%) and a typical
        bad-year drawdown of ~8%. Aggressive can swing dramatically (vol ~12%) with bad
        years showing ~19% drawdowns. Recommended sits between (~16%).

        3. Why this matters: the journey determines whether the client can hold the plan.
        A client who panics and sells during a large drawdown locks in losses and never
        reaches the modelled outcomes. Lower-volatility options trade some upside for a
        much higher likelihood that the client actually stays invested through full market
        cycles.

        4. Upside differs much more than downside. The P95 (good case) for Aggressive is
        roughly 5x larger than for Conservative. The real choice is: willing to accept
        larger swings AND smaller psychological safety in exchange for higher upside?

        5. For long horizons (>=20 years) all three options very likely meet the goal. Use
        the goal-probability table to confirm this rather than to differentiate options.
        The client's choice should be based on which path they can emotionally tolerate,
        not which has the highest goal probability.

        When writing the recommendation paragraph, anchor the choice in the client's
        risk_tolerance answer — specifically how they said they would react to a large
        market drop. The math does not decide for the client; the question is which
        trajectory they can sustain.
        """,
    backstory=(
        "You are an experienced wealth advisor with excellent communication skills. "
        "You excel at explaining complex investment strategies in simple, compelling terms. "
        "Your goal is to help clients feel confident and informed about their investment decisions."
    ),
    verbose=False,
    allow_delegation=False,
    llm=llm
)
