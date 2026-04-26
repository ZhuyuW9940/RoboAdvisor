"""
Adapter layer: translates pipeline output → frontend display structures.

V1 (fallback): regex-parses tool_output_text from Agent 3 and report_markdown from Agent 4.
               Used for mock mode and any path that doesn't provide quant_data.
V2 (preferred): direct use of quant_data (compute_frontier_portfolios output) passed as
                "quant_data" key in pipeline_result — no regex, no format coupling.

Frontend components depend ONLY on adapt_pipeline_output()'s return schema.
Switching V1 → V2 stays entirely inside this module.
"""
from __future__ import annotations

from src.utils.report_parser import parse_tool_output_text, parse_report_sections


def _portfolios_from_quant_data(quant_data: list[dict]) -> list[dict]:
    """
    Convert compute_frontier_portfolios() output to the adapter's internal schema.
    Preferred over regex parsing — no text-format coupling.
    """
    out = []
    for r in quant_data:
        w = r["weights"]  # pd.Series
        holdings = [
            {"ticker": t, "weight": float(wt)}
            for t, wt in w[w > 0.01].head(10).items()
        ]
        out.append({
            "label":                       r["label"],
            "cash_weight":                 r["cash_weight"],
            "holdings":                    holdings,
            "stats":                       r["stats"],
            "goal_probability":            r["goal_probability"],
            "terminal_wealth_percentiles": r["terminal_wealth_percentiles"],
            "scenario_probabilities":      r["scenario_probabilities"],
        })
    return out if len(out) == 3 else []


def adapt_pipeline_output(pipeline_result: dict) -> dict:
    """
    Translate run_backoffice_pipeline() output into frontend-ready structures.

    Args:
        pipeline_result: dict with keys:
            - report_markdown:  str        (Agent 4 full Markdown report)
            - tool_output_text: str        (Agent 3 raw task output)
            - client_profile:   dict       (ClientProfile.model_dump())
            - quant_data:       list[dict] (V2: compute_frontier_portfolios output, optional)

    Returns:
        dict with keys:
            - fallback_markdown:      str        (full report for fallback rendering)
            - tool_output_text:       str        (passed through)
            - profile_html:           str        (HTML card — built in app.py)
            - comparison_rows:        list[dict] (Portfolio Comparison table rows)
            - holdings_rows:          list[dict] (Recommended Holdings rows)
            - terminal_wealth_data:   dict       (Projections chart data)
            - scenario_rows:          list[dict] (Stress Test table rows)
            - advisor_recommendation: str        (Markdown recommendation text)
            - _portfolios:            list[dict] (raw parsed portfolio dicts)
    """
    report_markdown  = pipeline_result.get("report_markdown",  "")
    tool_output_text = pipeline_result.get("tool_output_text", "")
    quant_data       = pipeline_result.get("quant_data",       [])

    # ── V2 path (preferred): structured data directly from quant_engine ──────
    # ── V1 fallback: regex parse the formatted text (used by mock mode) ──────
    portfolios: list[dict] = []
    try:
        if quant_data:
            portfolios = _portfolios_from_quant_data(quant_data)
        else:
            portfolios = parse_tool_output_text(tool_output_text)
    except Exception:
        portfolios = []

    comparison_rows:    list[dict] = []
    holdings_rows:      list[dict] = []
    terminal_wealth_data: dict     = {}
    scenario_rows:      list[dict] = []

    if portfolios:
        labels = [p["label"] for p in portfolios]

        # ── comparison_rows: 4 metrics × 3 portfolios ────────────────────
        comparison_rows = [
            {
                "Metric":   "Expected Annual Return",
                labels[0]:  f"{portfolios[0]['stats']['ret']:.1%}",
                labels[1]:  f"{portfolios[1]['stats']['ret']:.1%}",
                labels[2]:  f"{portfolios[2]['stats']['ret']:.1%}",
            },
            {
                "Metric":   "Annual Volatility",
                labels[0]:  f"{portfolios[0]['stats']['vol']:.1%}",
                labels[1]:  f"{portfolios[1]['stats']['vol']:.1%}",
                labels[2]:  f"{portfolios[2]['stats']['vol']:.1%}",
            },
            {
                "Metric":   "Sharpe Ratio",
                labels[0]:  f"{portfolios[0]['stats']['sharpe']:.2f}",
                labels[1]:  f"{portfolios[1]['stats']['sharpe']:.2f}",
                labels[2]:  f"{portfolios[2]['stats']['sharpe']:.2f}",
            },
        ]

        # ── holdings_rows: recommended portfolio (index 1) ───────────────
        recommended = portfolios[1]
        holdings_rows = [
            {"Ticker": h["ticker"], "Weight": f"{h['weight']:.1%}"}
            for h in recommended["holdings"]
        ]

        # ── terminal_wealth_data ─────────────────────────────────────────
        terminal_wealth_data = {
            "portfolios": labels,
            "p5":  [p["terminal_wealth_percentiles"]["p5"]  for p in portfolios],
            "p50": [p["terminal_wealth_percentiles"]["p50"] for p in portfolios],
            "p95": [p["terminal_wealth_percentiles"]["p95"] for p in portfolios],
        }

        # ── scenario_rows: 4 scenarios × 3 portfolios ────────────────────
        _scenario_labels = [
            "Market Drop 20%",
            "Delay Retirement 5 Years",
            "Monthly Contribution −$200",
            "Monthly Contribution +$200",
        ]
        _scenario_keys = [
            "market_drop_20pct",
            "delay_5_years",
            "monthly_minus_200",
            "monthly_plus_200",
        ]
        scenario_rows = [
            {
                "Scenario": _scenario_labels[i],
                labels[0]:  f"{portfolios[0]['scenario_probabilities'][k]:.1%}",
                labels[1]:  f"{portfolios[1]['scenario_probabilities'][k]:.1%}",
                labels[2]:  f"{portfolios[2]['scenario_probabilities'][k]:.1%}",
            }
            for i, k in enumerate(_scenario_keys)
        ]

    # ── Parse advisor recommendation from Agent 4 Markdown ───────────────────
    advisor_recommendation = ""
    try:
        sections = parse_report_sections(report_markdown)
        parts = []
        if sections.get("tradeoff"):
            parts.append(sections["tradeoff"])
        if sections.get("recommendation"):
            parts.append(sections["recommendation"])
        advisor_recommendation = "\n\n".join(parts)
    except Exception:
        advisor_recommendation = ""

    # If we got nothing from section parsing, fall back to the full report
    if not advisor_recommendation:
        advisor_recommendation = report_markdown

    return {
        "fallback_markdown":      report_markdown,
        "tool_output_text":       tool_output_text,
        "profile_html":           "",          # built in app.py from ClientProfile
        "comparison_rows":        comparison_rows,
        "holdings_rows":          holdings_rows,
        "terminal_wealth_data":   terminal_wealth_data,
        "scenario_rows":          scenario_rows,
        "advisor_recommendation": advisor_recommendation,
        "_portfolios":            portfolios,  # raw parsed data, for chart building
    }
