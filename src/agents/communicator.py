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
        results into actionable recommendations for the client. Ensure the advice aligns with 
        the client's profile and portfolio allocation.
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
