import os
from crewai.tools import tool
from src.tools.quant_engine import build_returns_matrix, compute_frontier_portfolios

# 数据文件路径（相对于项目根目录）
_DATA_PATH = os.path.join(os.path.dirname(__file__), "../../data/sp100_daily.csv")


@tool("Portfolio Optimizer")
def run_optimization(
    # ── Target (recommended) portfolio — from CIO QuantConstraints ──
    risk_aversion: float,
    equity_max_weight: float,
    # ── Conservative portfolio — from CIO QuantConstraints ──
    conservative_risk_aversion: float,
    conservative_equity_max_weight: float,
    conservative_label: str,
    # ── Aggressive portfolio — from CIO QuantConstraints ──
    aggressive_risk_aversion: float,
    aggressive_equity_max_weight: float,
    aggressive_label: str,
    # ── Client parameters — injected directly from validated ClientProfile ──
    # No defaults: if the agent omits these the tool will raise a TypeError,
    # surfacing the bug immediately instead of silently using wrong values.
    initial_wealth: float,
    monthly_contribution: float,
    horizon_years: int,
    goal_amount: float,
) -> str:
    """
    Run mean-variance portfolio optimization for three points on the efficient frontier
    (conservative, recommended, aggressive) and return a formatted comparison report.

    Args:
        risk_aversion:                    Lambda for the recommended portfolio (higher = more conservative).
        equity_max_weight:                Per-asset weight cap for the recommended portfolio.
        conservative_risk_aversion:       Lambda for the conservative portfolio.
        conservative_equity_max_weight:   Per-asset weight cap for the conservative portfolio.
        conservative_label:               Short descriptive label for the conservative option.
        aggressive_risk_aversion:         Lambda for the aggressive portfolio.
        aggressive_equity_max_weight:     Per-asset weight cap for the aggressive portfolio.
        aggressive_label:                 Short descriptive label for the aggressive option.
        initial_wealth:                   Client's initial investment in USD.
        monthly_contribution:             Client's planned monthly contribution in USD.
        horizon_years:                    Investment horizon in years.
        goal_amount:                      Client's target wealth goal in USD.

    Returns:
        A formatted text report comparing all three portfolios across holdings,
        performance statistics, and goal achievement probabilities.
    """
    returns = build_returns_matrix(_DATA_PATH)

    configs = [
        {
            "label":         "Capital Preservation, Lower Volatility",
            "risk_aversion": conservative_risk_aversion,
            "cap":           conservative_equity_max_weight,
        },
        {
            "label":         "Recommended Portfolio",
            "risk_aversion": risk_aversion,
            "cap":           equity_max_weight,
        },
        {
            "label":         "Growth Focus, Higher Volatility",
            "risk_aversion": aggressive_risk_aversion,
            "cap":           aggressive_equity_max_weight,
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
            f"── {r['label']} (λ={r['risk_aversion']}, cap={r['cap']:.0%}) ──",
            f"  Top Holdings:",
            holdings_str,
            f"  Performance (annualized):",
            f"    Expected Return : {r['stats']['ret']:.2%}",
            f"    Volatility      : {r['stats']['vol']:.2%}",
            f"    Sharpe Ratio    : {r['stats']['sharpe']:.2f}",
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
