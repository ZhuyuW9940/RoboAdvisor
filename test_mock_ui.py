"""
test_mock_ui.py  —  UI smoke test (zero API calls)

Launches a Gradio app pre-filled with realistic fake pipeline data.
Tests the EXACT same code path as the real "Generate My Plan" flow:
  mock data → adapt_pipeline_output() → chart builders → Gradio components

Run with:
    python test_mock_ui.py
Then open http://localhost:7861 and verify:
  - All 5 plan sub-tabs contain content
  - Charts are visible (comparison bar, pie, terminal wealth bar, scenario bar)
  - Dataframes are populated
  - Profile card renders
  - Advisor recommendation text appears
"""
from __future__ import annotations

import gradio as gr

from main import ClientProfile
from src.utils.adapter import adapt_pipeline_output
from src.utils.chart_builder import (
    build_comparison_chart,
    build_allocation_pie,
    build_terminal_wealth_chart,
    build_scenario_chart,
)
from app import _build_profile_card

# ── Mock pipeline output ──────────────────────────────────────────────────────
# tool_output_text must exactly match the format produced by quant_tools.py
# (see report_parser.py §10.4 for the regex patterns being tested)

MOCK_TOOL_OUTPUT = """\
=== Efficient Frontier — Three Portfolio Options ===
Client Parameters: $100,000 initial | $1,000/month | 20-year horizon | $1,500,000 goal

── Capital Preservation (λ=8.0, cap=15%) ──
  Top Holdings:
  JNJ: 15.0% | PG: 14.2% | KO: 13.8% | VZ: 12.5% | MRK: 11.1% | PEP: 10.8% | T: 9.2% | WMT: 8.5%
  Performance (annualized):
    Expected Return : 6.20%
    Volatility      : 10.50%
    Sharpe Ratio    : 0.40
  Goal Simulation ($1,500,000 over 20 yrs):
    Base probability: 48.3%
    Terminal wealth — P5: $420,000 | P50: $780,000 | P95: $1,450,000
  Stress Scenarios:
    Market drop 20% : 41.2%
    Delay 5 years   : 67.8%
    Monthly -$200   : 35.6%
    Monthly +$200   : 58.4%

── Recommended Portfolio (λ=3.0, cap=25%) ──
  Top Holdings:
  AAPL: 24.8% | MSFT: 22.1% | AMZN: 18.5% | GOOGL: 15.3% | META: 9.7% | NVDA: 5.2%
  Performance (annualized):
    Expected Return : 9.40%
    Volatility      : 16.80%
    Sharpe Ratio    : 0.44
  Goal Simulation ($1,500,000 over 20 yrs):
    Base probability: 68.7%
    Terminal wealth — P5: $580,000 | P50: $1,250,000 | P95: $2,800,000
  Stress Scenarios:
    Market drop 20% : 61.4%
    Delay 5 years   : 82.3%
    Monthly -$200   : 55.9%
    Monthly +$200   : 75.6%

── High Growth (λ=1.2, cap=35%) ──
  Top Holdings:
  NVDA: 34.8% | TSLA: 28.6% | META: 20.4% | AMZN: 16.2%
  Performance (annualized):
    Expected Return : 13.60%
    Volatility      : 26.40%
    Sharpe Ratio    : 0.44
  Goal Simulation ($1,500,000 over 20 yrs):
    Base probability: 74.2%
    Terminal wealth — P5: $320,000 | P50: $1,680,000 | P95: $6,500,000
  Stress Scenarios:
    Market drop 20% : 65.1%
    Delay 5 years   : 84.7%
    Monthly -$200   : 60.3%
    Monthly +$200   : 80.1%
"""

MOCK_REPORT_MARKDOWN = """\
## Portfolio Comparison — Three Options

| Metric | Capital Preservation | Recommended Portfolio | High Growth |
|--------|----------------------|----------------------|-------------|
| Expected Annual Return | 6.2% | 9.4% | 13.6% |
| Annual Volatility | 10.5% | 16.8% | 26.4% |
| Sharpe Ratio | 0.40 | 0.44 | 0.44 |
| Goal Achievement Prob. | 48.3% | 68.7% | 74.2% |

## Recommended Portfolio Holdings

The recommended portfolio is a balanced growth portfolio with a 20-asset cap.

## Stress Scenarios & Projections

Scenario analysis shows the recommended portfolio performs well across market conditions.

## Trade-Off Narrative

By choosing **High Growth** over **Capital Preservation**, you accept 15.9% more
annual volatility in exchange for a goal probability that rises from 48% to 74%.
The Recommended Portfolio offers the best risk-adjusted balance: 68.7% goal
probability with 16.8% volatility — nearly the same Sharpe ratio as the
aggressive option but with significantly less downside risk.

## Personalised Recommendation

Based on your 20-year horizon and moderate risk tolerance, the **Recommended
Portfolio** is the optimal choice. It provides a 68.7% probability of reaching
your $1.5M goal while limiting downside (P5 = $580K vs $320K in the aggressive
option). We suggest reviewing your allocation every 3 years as you approach
your target date.
"""

MOCK_PROFILE_SUMMARY = """\
PROFILE_SUMMARY:
- time_horizon: 20 years
- primary_goal: retirement savings
- capital_and_contributions: $100,000 initial, $1,000/month
- risk_tolerance: moderate — would hold through a 20% drop without panic
- liquidity_needs: no significant withdrawals in the next 3 years
"""

MOCK_CLIENT_PROFILE = ClientProfile(
    initial_wealth=100_000.0,
    monthly_contribution=1_000.0,
    horizon_years=20,
    goal_amount=1_500_000.0,
)

# ── Build adapted data ────────────────────────────────────────────────────────

print("Building mock adapted data...")
pipeline_result = {
    "report_markdown":  MOCK_REPORT_MARKDOWN,
    "tool_output_text": MOCK_TOOL_OUTPUT,
    "client_profile":   MOCK_CLIENT_PROFILE.model_dump(),
}
adapted = adapt_pipeline_output(pipeline_result)
print(f"  comparison_rows: {len(adapted['comparison_rows'])}")
print(f"  holdings_rows:   {len(adapted['holdings_rows'])}")
print(f"  terminal_wealth portfolios: {adapted['terminal_wealth_data'].get('portfolios', [])}")
print(f"  scenario_rows:   {len(adapted['scenario_rows'])}")
parsing_ok = bool(adapted["comparison_rows"])
print(f"  parsing_ok: {parsing_ok}")

# ── Build charts ──────────────────────────────────────────────────────────────

print("Building charts...")
comparison_chart = build_comparison_chart(adapted["comparison_rows"])
holdings_pie     = build_allocation_pie(adapted["holdings_rows"])
terminal_chart   = build_terminal_wealth_chart(
    adapted["terminal_wealth_data"],
    goal_amount=MOCK_CLIENT_PROFILE.goal_amount,
)
scenario_chart = build_scenario_chart(adapted["scenario_rows"])
profile_card   = _build_profile_card(MOCK_CLIENT_PROFILE, MOCK_PROFILE_SUMMARY)
print("Charts built OK.")

fallback_text = adapted["fallback_markdown"] or "*No data*"

# ── Gradio layout (mirrors app.py plan tab exactly) ──────────────────────────

_CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto; }
"""

with gr.Blocks(title="RoboAdvisor — UI Mock Test", css=_CSS) as demo:

    gr.Markdown(
        "# RoboAdvisor — UI Smoke Test\n"
        "*Mock data injected — no API calls. Verify all visualizations render correctly.*"
    )

    with gr.Tabs():

        with gr.Tab("📋 Profile Summary"):
            gr.HTML(value=profile_card)

        with gr.Tab("📊 Portfolio Comparison"):
            gr.Dataframe(
                value=adapted["comparison_rows"] or None,
                label="Portfolio Metrics (3 portfolios × 4 metrics)",
                interactive=False,
                wrap=True,
            )
            gr.Plot(value=comparison_chart, label="Portfolio Comparison Chart")
            if not parsing_ok:
                gr.Markdown(value=fallback_text)

        with gr.Tab("📂 Recommended Holdings"):
            gr.Dataframe(
                value=adapted["holdings_rows"] or None,
                label="Top Holdings — Recommended Portfolio",
                interactive=False,
                wrap=True,
            )
            gr.Plot(value=holdings_pie, label="Holdings Allocation Pie Chart")
            if not parsing_ok:
                gr.Markdown(value=fallback_text)

        with gr.Tab("📈 Projections & Scenarios"):
            gr.Plot(value=terminal_chart, label="Terminal Wealth Projections (P5 / P50 / P95)")
            gr.Dataframe(
                value=adapted["scenario_rows"] or None,
                label="Scenario Analysis (4 scenarios × 3 portfolios)",
                interactive=False,
                wrap=True,
            )
            gr.Plot(value=scenario_chart, label="Goal Achievement Probability by Scenario")
            if not parsing_ok:
                gr.Markdown(value=fallback_text)

        with gr.Tab("💡 Advisor Recommendation"):
            gr.Markdown(value=adapted["advisor_recommendation"])
            if not parsing_ok:
                gr.Markdown(value=fallback_text)

    gr.Markdown(
        "---\n"
        "**What to check:**\n"
        "- All 4 charts visible (bar chart, pie, bar, bar)\n"
        "- Both dataframes populated (Portfolio Comparison + Scenario Analysis)\n"
        "- Holdings table populated\n"
        "- Profile card in first tab\n"
        "- Advisor text in last tab\n\n"
        "If all the above look correct, the visualization layer is confirmed working.\n"
        "The only remaining unknown is whether the AI pipeline (Agents 2-4) succeeds."
    )

if __name__ == "__main__":
    demo.launch(server_port=7861, show_error=True)
