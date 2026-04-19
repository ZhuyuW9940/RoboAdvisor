import os
import re
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from crewai import Task, Crew, Process, LLM

load_dotenv()

# 1. 导入你的 Agent 1 (前台顾问)
from src.agents.client_profiler import RoboAdvisorChat

# 2. 导入你的中后台 Agents
from src.agents.portfolio_builder import portfolio_builder
from src.agents.simulator import quantitative_simulator
from src.agents.communicator import wealth_communicator

# ==========================================
# 数据契约
# ==========================================

class ClientProfile(BaseModel):
    """
    Structured numeric parameters extracted from Agent 1's text summary.
    Used as the validated handoff object from Phase 1 → Phase 2.
    All fields have sensible defaults so the pipeline never crashes on a
    missing value; a warning is printed when defaults are applied.
    """
    initial_wealth:       float = Field(default=50_000.0,    ge=0,         description="Initial investment in USD")
    monthly_contribution: float = Field(default=800.0,       ge=0,         description="Monthly contribution in USD")
    horizon_years:        int   = Field(default=25,          ge=1, le=50,  description="Investment horizon in years")
    goal_amount:          float = Field(default=1_500_000.0, ge=0,         description="Target wealth goal in USD")


class QuantConstraints(BaseModel):
    """Agent 2 输出给 Agent 3 的三套投资组合约束参数（对应 efficient frontier 上的三个点）"""
    # ── Recommended (target) portfolio ──
    risk_aversion:                  float = Field(description="Risk aversion lambda for the recommended portfolio")
    equity_max_weight:              float = Field(description="Per-asset weight cap for the recommended portfolio")
    # ── Conservative portfolio ──
    conservative_risk_aversion:     float = Field(description="Risk aversion lambda for the conservative portfolio")
    conservative_equity_max_weight: float = Field(description="Per-asset weight cap for the conservative portfolio")
    conservative_label:             str   = Field(description="Short descriptive label for the conservative option")
    # ── Aggressive portfolio ──
    aggressive_risk_aversion:       float = Field(description="Risk aversion lambda for the aggressive portfolio")
    aggressive_equity_max_weight:   float = Field(description="Per-asset weight cap for the aggressive portfolio")
    aggressive_label:               str   = Field(description="Short descriptive label for the aggressive option")


# ==========================================
# Phase 1 → Phase 2 结构化解析层
# ==========================================

_extraction_llm = LLM(
    model="gemini/gemini-1.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.0   # deterministic — this is a data extraction task, not reasoning
)

_EXTRACTION_SYSTEM = """\
You are a data extraction assistant. Extract numeric financial parameters from the client profile text.
Output ONLY a valid JSON object with exactly these four keys:
{
  "initial_wealth":       <float: initial lump-sum investment in USD>,
  "monthly_contribution": <float: regular monthly contribution in USD>,
  "horizon_years":        <integer: years until the client needs the money>,
  "goal_amount":          <float: target portfolio value in USD>
}

Conversion rules:
- "$50,000"  → 50000.0    |  "20 years" → 20    |  "$800/month" → 800.0
- "k" suffix → multiply by 1000  (e.g. "$500k" → 500000.0)
- If goal_amount is not explicitly stated, infer from context:
    retirement / long-term wealth building → 1500000.0
    house down-payment → 100000.0
    education fund → 200000.0
- If a value is genuinely absent, use the default:
    initial_wealth=50000, monthly_contribution=800, horizon_years=25, goal_amount=1500000
- Output ONLY the JSON object — no markdown fences, no explanation.
"""

def parse_client_profile(summary_text: str) -> ClientProfile:
    """
    One-shot LLM extraction of numeric fields from Agent 1's free-text summary.
    Falls back to ClientProfile defaults on any parsing or validation failure,
    so Phase 2 always receives a well-typed object.
    """
    try:
        response = str(_extraction_llm.call([
            {"role": "system", "content": _EXTRACTION_SYSTEM},
            {"role": "user",   "content": summary_text},
        ]))
        # Strip markdown code fences the model may add despite instructions
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response).strip()
        data = json.loads(cleaned)
        profile = ClientProfile(**data)
        print(f"\n[Parsed ClientProfile] {profile.model_dump()}")
        return profile
    except (json.JSONDecodeError, ValidationError, Exception) as e:
        print(f"[Warning] ClientProfile parsing failed ({e}); falling back to defaults.")
        return ClientProfile()


# ==========================================
# Phase 2 Pipeline (callable by Gradio app)
# ==========================================

def run_backoffice_pipeline(
    client_profile_summary: str,
    client_profile: "ClientProfile",
) -> dict:
    """
    Assemble and run the back-office multi-agent crew (Agents 2, 3, 4).

    Args:
        client_profile_summary: Free-text summary produced by Agent 1.
        client_profile:         Validated ClientProfile from parse_client_profile().

    Returns:
        {
            "report_markdown":  str,   # Agent 4's full Markdown report
            "tool_output_text": str,   # Agent 3's task raw output (stable f-string format)
            "client_profile":   dict,  # ClientProfile.model_dump()
        }
    """
    # Task 2: CIO (Agent 2) — design three efficient-frontier configurations
    task2_strategizing = Task(
        description=(
            f"Read the following client profile compiled by the front-office advisor:\n\n"
            f"{client_profile_summary}\n\n"
            f"Design THREE portfolio configurations for this client — conservative, recommended, "
            f"and aggressive — each with its own risk_aversion (lambda) and equity_max_weight, "
            f"plus a short label for the conservative and aggressive options. "
            f"The three lambdas must be meaningfully spaced so the client can see a clear "
            f"risk-return trade-off when all three are presented side by side."
        ),
        expected_output=(
            "A JSON object with exactly eight keys: risk_aversion, equity_max_weight, "
            "conservative_risk_aversion, conservative_equity_max_weight, conservative_label, "
            "aggressive_risk_aversion, aggressive_equity_max_weight, aggressive_label. "
            "Output ONLY the raw JSON object — no markdown fences, no explanation."
        ),
        agent=portfolio_builder,
    )

    # Task 3: Quant Analyst (Agent 3) — run optimizer with CIO constraints + client params
    task3_simulating = Task(
        description=(
            f"Using ALL THREE portfolio configurations from the CIO's output "
            f"(conservative, recommended, aggressive — each with its own risk_aversion, "
            f"equity_max_weight, and label), call the Portfolio Optimizer tool ONCE.\n\n"
            f"CRITICAL: You MUST pass the following four client parameters as explicit tool "
            f"arguments with EXACTLY these values. The tool has no defaults for these — "
            f"omitting them will cause an error:\n"
            f"  - initial_wealth:       {client_profile.initial_wealth}\n"
            f"  - monthly_contribution: {client_profile.monthly_contribution}\n"
            f"  - horizon_years:        {client_profile.horizon_years}\n"
            f"  - goal_amount:          {client_profile.goal_amount}\n\n"
            f"The tool requires all eight CIO parameters plus these four client parameters. "
            f"Do not modify any of the injected client values."
        ),
        expected_output=(
            "A formatted comparison report showing all three portfolios with their "
            "holdings, performance statistics, and goal achievement probabilities."
        ),
        agent=quantitative_simulator,
    )

    # Task 4: Wealth Advisor (Agent 4) — write the final Markdown investment report
    task4_communicating = Task(
        description=(
            f"Using the client profile below and the THREE portfolio optimization results "
            f"from the previous step, write a professional investment report that helps the "
            f"client make an informed choice between the three options.\n\n"
            f"Client profile:\n{client_profile_summary}\n\n"
            f"The report MUST include:\n"
            f"1. A side-by-side comparison table of all three portfolios showing: "
            f"expected return, volatility, Sharpe ratio, and goal achievement probability.\n"
            f"2. A detailed holdings breakdown (ticker + weight) for the RECOMMENDED portfolio.\n"
            f"3. A trade-off narrative: explain in plain language what the client gains and "
            f"loses by choosing the conservative vs. the aggressive option "
            f"(e.g. 'By accepting X% more volatility, your goal probability rises from Y% to Z%').\n"
            f"4. Stress scenario results for all three portfolios.\n"
            f"5. A personalised recommendation (2-3 sentences) explaining which portfolio "
            f"best fits this specific client's situation and why.\n"
            f"Format the output clearly using Markdown."
        ),
        expected_output=(
            "A Markdown investment report with a three-portfolio comparison table, "
            "recommended portfolio holdings, trade-off narrative, stress scenarios, "
            "and a personalised recommendation."
        ),
        agent=wealth_communicator,
    )

    backoffice_crew = Crew(
        agents=[portfolio_builder, quantitative_simulator, wealth_communicator],
        tasks=[task2_strategizing, task3_simulating, task4_communicating],
        process=Process.sequential, # Default
        verbose=True,
    )

    crew_output = backoffice_crew.kickoff()

    # Agent 4's final Markdown report (last task output)
    report_markdown = str(crew_output)

    # Agent 3's raw task output — contains the stable f-string tool text used by
    # the V1 regex parser.  Falls back to empty string if the attribute is absent.
    tool_output_text = ""
    try:
        tasks_out = getattr(crew_output, "tasks_output", None)
        if tasks_out and len(tasks_out) >= 2:
            tool_output_text = tasks_out[1].raw or ""
    except Exception:
        pass

    return {
        "report_markdown":  report_markdown,
        "tool_output_text": tool_output_text,
        "client_profile":   client_profile.model_dump(),
    }


# ==========================================
# 主程序
# ==========================================

def main():
    print("--- Starting RoboAdvisor System ---")

    # Phase 1: front-office conversation (Agent 1)
    print("Agent 1 (Client Profiler) is receiving the client...")
    chat_app = RoboAdvisorChat()
    client_profile_summary = chat_app.run_chat_loop()

    if not client_profile_summary:
        print("Conversation ended. No valid client profile was generated.")
        return

    print("\n--- Phase 1 Complete: Client profile successfully obtained ---")

    # Structured parsing: Phase 1 → Phase 2 bridge
    client_profile = parse_client_profile(client_profile_summary)

    print("\n--- Transferring profile to the back-office investment research team (Agents 2, 3, 4) ---")

    # Phase 2: back-office pipeline
    result = run_backoffice_pipeline(client_profile_summary, client_profile)

    # Phase 3: present results
    print("\n" + "=" * 50)
    print("Final Wealth Management Report:")
    print("=" * 50)
    print(result["report_markdown"])


if __name__ == "__main__":
    main()
