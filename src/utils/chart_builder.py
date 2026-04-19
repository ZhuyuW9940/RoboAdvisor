"""
Plotly chart builders for the RoboAdvisor frontend.

All functions return a plotly.graph_objects.Figure and include
titles and axis labels per PRD §7.2.
"""
from __future__ import annotations

import plotly.graph_objects as go

# ── Portfolio colour palette (PRD §3.2.2) ────────────────────────────────────

_COLORS = [
    "#7A8B99",  # Conservative — Capital Preservation
    "#A3B19B",  # Recommended  — Recommended Portfolio
    "#C58A80",  # Aggressive   — Growth Maximization
]


def _color(label: str, idx: int) -> str:
    """Pick a deterministic colour from label keywords or fall back to index."""
    lo = label.lower()
    if "conserv" in lo:
        return "#7A8B99"
    if "recommend" in lo:
        return "#A3B19B"
    if "aggress" in lo:
        return "#C58A80"
    return _COLORS[idx % len(_COLORS)]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_float(val) -> float:
    """Convert a value to float, stripping a trailing '%' if present."""
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).rstrip("%").strip())
    except (ValueError, TypeError):
        return 0.0


# ── Chart functions ───────────────────────────────────────────────────────────

def build_comparison_chart(comparison_rows: list[dict]) -> go.Figure:
    """
    Grouped bar chart: 3 portfolios × 4 metrics
    (Expected Annual Return, Annual Volatility, Sharpe Ratio, Goal Achievement Prob.).

    comparison_rows: list of dicts with keys "Metric" + one key per portfolio label.
    Numeric values stored as strings like "6.7%" or "0.32".
    """
    if not comparison_rows:
        fig = go.Figure()
        fig.update_layout(title="Portfolio Comparison (no data available)")
        return fig

    metrics = [row["Metric"] for row in comparison_rows]
    portfolio_names = [k for k in comparison_rows[0] if k != "Metric"]

    fig = go.Figure()
    for idx, name in enumerate(portfolio_names):
        values: list[float] = [_to_float(row.get(name, 0)) for row in comparison_rows]

        fig.add_trace(go.Bar(
            name=name,
            x=metrics,
            y=values,
            marker_color=_color(name, idx),
        ))

    fig.update_layout(
        title="Portfolio Comparison — Key Metrics",
        xaxis_title="Metric",
        yaxis_title="Value (% for rates, raw for Sharpe)",
        barmode="group",
        legend_title="Portfolio",
        template="plotly_white",
        margin=dict(t=60, b=80),
    )
    return fig


def build_allocation_pie(holdings_rows: list[dict]) -> go.Figure:
    """
    Pie chart of the recommended portfolio's top 10 holdings with weight > 1%.
    Remaining weight is grouped as "Others".

    holdings_rows: list of dicts with keys "Ticker" and "Weight" (e.g. "20.0%").
    """
    if not holdings_rows:
        fig = go.Figure()
        fig.update_layout(title="Recommended Portfolio Allocation (no data available)")
        return fig

    # Parse weights and filter > 1%
    parsed = []
    for row in holdings_rows:
        try:
            w = _to_float(row.get("Weight", "0%")) / 100
        except (ValueError, TypeError):
            continue
        if w > 0.01:
            parsed.append((row["Ticker"], w))

    # Sort descending, keep top 10
    parsed.sort(key=lambda x: x[1], reverse=True)
    top10 = parsed[:10]

    others = max(0.0, 1.0 - sum(w for _, w in top10))

    labels = [t for t, _ in top10]
    values = [w for _, w in top10]
    if others > 0.001:
        labels.append("Others")
        values.append(others)

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.3,
        textinfo="label+percent",
    ))
    fig.update_layout(
        title="Recommended Portfolio — Top Holdings Allocation",
        template="plotly_white",
        margin=dict(t=60),
    )
    return fig


def build_terminal_wealth_chart(
    terminal_wealth_data: dict,
    goal_amount: float,
) -> go.Figure:
    """
    Grouped bar chart: P5 / P50 / P95 terminal wealth for each of the 3 portfolios,
    with a horizontal dashed line at goal_amount.

    terminal_wealth_data: {
        "portfolios": list[str],
        "p5":  list[float],
        "p50": list[float],
        "p95": list[float],
    }
    """
    if not terminal_wealth_data or not terminal_wealth_data.get("portfolios"):
        fig = go.Figure()
        fig.update_layout(title="Terminal Wealth Projections (no data available)")
        return fig

    portfolios = terminal_wealth_data["portfolios"]

    percentile_specs = [
        ("P5 — Pessimistic",  terminal_wealth_data.get("p5",  []),  0.5),
        ("P50 — Median",      terminal_wealth_data.get("p50", []),  0.8),
        ("P95 — Optimistic",  terminal_wealth_data.get("p95", []),  1.0),
    ]

    fig = go.Figure()
    for pname, pvals, opacity in percentile_specs:
        fig.add_trace(go.Bar(
            name=pname,
            x=portfolios,
            y=pvals,
            opacity=opacity,
        ))

    # Dashed goal line
    if goal_amount > 0:
        fig.add_hline(
            y=goal_amount,
            line_dash="dash",
            line_color="orange",
            line_width=2,
            annotation_text=f"Goal: ${goal_amount:,.0f}",
            annotation_position="top right",
        )

    fig.update_layout(
        title="Terminal Wealth Projections (P5 / P50 / P95)",
        xaxis_title="Portfolio",
        yaxis_title="Terminal Wealth (USD)",
        barmode="group",
        legend_title="Percentile",
        template="plotly_white",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        margin=dict(t=60, b=60),
    )
    return fig


def build_scenario_chart(scenario_rows: list[dict]) -> go.Figure:
    """
    Grouped bar chart: goal achievement probability under 4 scenarios × 3 portfolios.

    scenario_rows: list of dicts with keys "Scenario" + one key per portfolio label.
    Values are strings like "58.1%".
    """
    if not scenario_rows:
        fig = go.Figure()
        fig.update_layout(title="Scenario Analysis (no data available)")
        return fig

    scenarios = [row["Scenario"] for row in scenario_rows]
    portfolio_names = [k for k in scenario_rows[0] if k != "Scenario"]

    fig = go.Figure()
    for idx, name in enumerate(portfolio_names):
        values = [_to_float(row.get(name, 0)) for row in scenario_rows]
        fig.add_trace(go.Bar(
            name=name,
            x=scenarios,
            y=values,
            marker_color=_color(name, idx),
        ))

    fig.update_layout(
        title="Goal Achievement Probability by Scenario",
        xaxis_title="Scenario",
        yaxis_title="Goal Achievement Probability (%)",
        barmode="group",
        legend_title="Portfolio",
        template="plotly_white",
        xaxis_tickangle=-20,
        margin=dict(t=60, b=100),
    )
    return fig
