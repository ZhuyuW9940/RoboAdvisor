import os
from crewai.tools import tool
from src.tools.quant_engine import build_returns_matrix, compute_frontier_portfolios

# 数据文件路径（相对于项目根目录）
_DATA_PATH = os.path.join(os.path.dirname(__file__), "../../data/sp100_daily.csv")

# Structured output from the last run_optimization call.
# Populated by the tool; consumed by adapt_pipeline_output (V2 path).
_last_result: list[dict] | None = None


@tool("Portfolio Optimizer")
def run_optimization(
    # ── CAL cash weights — from CIO QuantConstraints ──
    conservative_cash_weight: float,
    recommended_cash_weight:  float,
    aggressive_cash_weight:   float,
    # ── Client parameters — injected directly from validated ClientProfile ──
    # No defaults: if the agent omits these the tool will raise a TypeError,
    # surfacing the bug immediately instead of silently using wrong values.
    initial_wealth: float,
    monthly_contribution: float,
    horizon_years: int,
    goal_amount: float,
) -> str:
    """
    Run Capital Allocation Line (CAL) portfolio construction for three cash-weight mixes
    of the max-Sharpe tangency portfolio, and return a formatted comparison report.

    Args:
        conservative_cash_weight:  Fraction held in cash for the conservative option (e.g. 0.50).
        recommended_cash_weight:   Fraction held in cash for the recommended option (e.g. 0.15).
        aggressive_cash_weight:    Fraction held in cash for the aggressive option (e.g. 0.00).
        initial_wealth:            Client's initial investment in USD.
        monthly_contribution:      Client's planned monthly contribution in USD.
        horizon_years:             Investment horizon in years.
        goal_amount:               Client's target wealth goal in USD.

    Returns:
        A formatted text report comparing all three portfolios across holdings,
        performance statistics, and goal achievement probabilities.
    """
    global _last_result
    returns = build_returns_matrix(_DATA_PATH)

    configs = [
        {
            "label":        "Capital Preservation, Lower Volatility",
            "cash_weight":  conservative_cash_weight,
        },
        {
            "label":        "Recommended Portfolio",
            "cash_weight":  recommended_cash_weight,
        },
        {
            "label":        "Growth Focus, Higher Volatility",
            "cash_weight":  aggressive_cash_weight,
        },
    ]

    results = compute_frontier_portfolios(
        returns,
        portfolio_configs=configs,
        goal_amount=goal_amount,
        horizon_years=horizon_years,
        initial_wealth=initial_wealth,
        monthly_contribution=monthly_contribution,
    )
    _last_result = results   # cache for V2 structured path in adapter

    # ── Format output ──────────────────────────────────────────────────────────
    lines = [
        f"=== Efficient Frontier — Three Portfolio Options ===",
        f"Client Parameters: ${initial_wealth:,.0f} initial | "
        f"${monthly_contribution:,.0f}/month | "
        f"{horizon_years}-year horizon | "
        f"${goal_amount:,.0f} goal\n",
    ]

    for r in results:
        percs = r["terminal_wealth_percentiles"]
        sc    = r["scenario_probabilities"]
        top   = r["weights"][r["weights"] > 0.01].head(10)
        holdings_str = "  " + " | ".join(f"{t}: {w:.1%}" for t, w in top.items())

        lines += [
            f"── {r['label']} (cash={r['cash_weight']:.0%}) ──",
            f"  Top Holdings:",
            holdings_str,
            f"  Performance (annualized):",
            f"    Expected Return : {r['stats']['ret']:.2%}",
            f"    Volatility      : {r['stats']['vol']:.2%}",
            f"    Sharpe Ratio    : {r['stats']['sharpe']:.2f}",
            f"    Typical Bad-Year Drawdown: {r['worst_12m_drawdown']:.1%}",
            f"  Goal Simulation (${goal_amount:,.0f} over {horizon_years} yrs):",
            f"    Base probability: {r['goal_probability']:.1%}",
            f"    Terminal wealth — P5: ${percs['p5']:,.0f} | P50: ${percs['p50']:,.0f} | P95: ${percs['p95']:,.0f}",
            f"  Stress Scenarios:",
            f"    Market drop 20% : {sc['market_drop_20pct']:.1%}",
            f"    Delay 5 years   : {sc['delay_5_years']:.1%}",
            f"    Monthly -$200   : {sc['monthly_minus_200']:.1%}",
            f"    Monthly +$200   : {sc['monthly_plus_200']:.1%}",
            "",
        ]

    return "\n".join(lines)
