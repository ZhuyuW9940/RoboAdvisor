"""
RoboAdvisor Gradio Frontend — app.py
Single-file Gradio application.

Architecture (v3 — simplified):
  Tab 1: Chat + slot progress panel.
  Tab 2: Single gr.HTML component that receives the entire rendered plan.
         No nested tabs, no gr.Dataframe, no gr.Plot.
         Generator outputs: 6 items only.
"""
from __future__ import annotations

import math
import re
import threading
import traceback

import gradio as gr
import mistune as _mistune

_md_render = _mistune.create_markdown(plugins=["table", "strikethrough"])

from src.agents.client_profiler import (
    RoboAdvisorChat,
    OPENING_MESSAGE,
    SLOT_KEYS,
)
from main import run_backoffice_pipeline, parse_client_profile, ClientProfile
from src.utils.adapter import adapt_pipeline_output

# ── Display labels for the 5 slots ──────────────────────────────────────────

SLOT_LABELS: dict[str, str] = {
    "time_horizon":              "Time Horizon",
    "primary_goal":              "Primary Goal",
    "capital_and_contributions": "Capital & Contributions",
    "risk_tolerance":            "Risk Tolerance",
    "liquidity_needs":           "Liquidity Needs",
}

# ── HTML builders ────────────────────────────────────────────────────────────

def _render_slot_progress(slot_status: dict) -> str:
    """Return an HTML snippet showing the 5-slot collection progress."""
    collected = sum(1 for v in slot_status.values() if v is not None)
    rows = []
    for key in SLOT_KEYS:
        value = slot_status.get(key)
        label = SLOT_LABELS[key]
        if value:
            rows.append(
                f'<div style="padding:5px 2px; color:#1e8449; font-size:0.92em;">'
                f'<span>&#9989;</span>&nbsp;'
                f'<strong>{label}:</strong>&nbsp;{value}</div>'
            )
        else:
            rows.append(
                f'<div style="padding:5px 2px; color:#7f8c8d; font-size:0.92em;">'
                f'<span>&#11036;</span>&nbsp;'
                f'<strong>{label}</strong></div>'
            )

    pct = int(collected / len(SLOT_KEYS) * 100)
    header = (
        f'<div style="margin-bottom:10px;">'
        f'<div style="font-weight:600; color:#4A6B8A; margin-bottom:6px;">'
        f'Profile Progress: {collected}/{len(SLOT_KEYS)}</div>'
        f'<div style="background:#dce4ea; border-radius:6px; height:8px;">'
        f'<div style="background:#4A6B8A; width:{pct}%; height:8px; '
        f'border-radius:6px; transition:width 0.3s;"></div>'
        f'</div></div>'
    )
    return header + "".join(rows)


def _loading_html() -> str:
    return (
        '<div style="text-align:center; padding:60px 20px; color:#2c3e50;">'
        '<div style="font-size:2.5em; margin-bottom:16px;">⏳</div>'
        '<div style="font-size:1.15em; font-weight:600; margin-bottom:8px;">'
        "Our investment team is analyzing your profile."
        "</div>"
        '<div style="color:#7f8c8d;">This usually takes about 1 minute. Please wait…</div>'
        "</div>"
    )


def _error_html(detail: str = "") -> str:
    safe = detail[:300].replace("<", "&lt;").replace(">", "&gt;") if detail else ""
    body = f'<div style="color:#7f8c8d; font-size:0.88em; margin-top:6px;">{safe}</div>' if safe else ""
    return (
        '<div style="text-align:center; padding:40px 20px;">'
        '<div style="font-size:2em; margin-bottom:12px;">⚠️</div>'
        '<div style="font-size:1.1em; font-weight:600; color:#c0392b; margin-bottom:6px;">'
        "An error occurred during analysis. Please try again."
        "</div>"
        f"{body}"
        "</div>"
    )


def _build_profile_card(
    client_profile: ClientProfile,
    profile_summary_text: str,
) -> str:
    def _extract(key: str) -> str:
        m = re.search(rf"-\s*{re.escape(key)}\s*:\s*(.+)", profile_summary_text, re.IGNORECASE)
        return m.group(1).strip() if m else "—"

    goal      = _extract("primary_goal")
    risk      = _extract("risk_tolerance")
    liquidity = _extract("liquidity_needs")

    rows = [
        ("🎯", "Goal",                 goal),
        ("💰", "Initial Investment",   f"${client_profile.initial_wealth:,.0f}"),
        ("📈", "Monthly Contribution", f"${client_profile.monthly_contribution:,.0f} / month"),
        ("⏳", "Time Horizon",         f"{client_profile.horizon_years} years"),
        ("🏦", "Target Amount",        f"${client_profile.goal_amount:,.0f}"),
        ("⚖️", "Risk Profile",         risk),
        ("💧", "Liquidity Needs",      liquidity),
    ]

    row_html = "".join(
        f'<tr>'
        f'<td style="padding:8px 12px; font-size:1.1em; width:36px;">{icon}</td>'
        f'<td style="padding:8px 12px; color:#5d6d7e; font-weight:600; '
        f'white-space:nowrap; width:180px;">{label}</td>'
        f'<td style="padding:8px 12px; color:#1a252f;">{value}</td>'
        f'</tr>'
        for icon, label, value in rows
    )

    return (
        '<div style="background:#f8f9fa; border:1px solid #dee2e6; '
        'border-radius:10px; padding:16px; margin-bottom:20px;">'
        '<div style="font-size:1.05em; font-weight:700; color:#4A6B8A; '
        'margin-bottom:12px; border-bottom:2px solid #4A6B8A; padding-bottom:6px;">'
        "📋 Your Investment Profile"
        "</div>"
        f'<table style="border-collapse:collapse; width:100%;">{row_html}</table>'
        "</div>"
    )


def _placeholder_tab2() -> str:
    return (
        '<div style="text-align:center; padding:60px 20px; color:#7f8c8d;">'
        '<div style="font-size:3em; margin-bottom:16px;">📋</div>'
        '<div style="font-size:1.2em; font-weight:600; margin-bottom:8px; color:#2c3e50;">'
        "Complete your consultation first"
        "</div>"
        "<div>Once you finish the conversation and click "
        "<strong>Generate My Plan</strong>, your personalised "
        "investment report will appear here.</div>"
        "</div>"
    )


# ── State factories ──────────────────────────────────────────────────────────

def _initial_slot_status() -> dict:
    return {k: None for k in SLOT_KEYS}


# ── Plan rendering helpers ────────────────────────────────────────────────────

def _rows_to_html_table(rows: list[dict]) -> str:
    """Convert list-of-dicts to a styled HTML table string (uses ra-table CSS class).
    Even rows (1-indexed) get an inline background so the stripe is reliable."""
    if not rows:
        return '<p style="color:#999; font-style:italic;">No data available.</p>'
    headers = list(rows[0].keys())
    th_cells = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = ""
    for i, row in enumerate(rows):
        stripe = ' style="background:#f8f9fa"' if i % 2 == 1 else ""
        cells  = "".join(f"<td>{row.get(h, '')}</td>" for h in headers)
        body_rows += f"<tr{stripe}>{cells}</tr>"
    return (
        f'<div class="ra-table-wrap">'
        f'<table class="ra-table">'
        f'<thead><tr>{th_cells}</tr></thead>'
        f'<tbody>{body_rows}</tbody>'
        f'</table></div>'
    )


def _build_terminal_wealth_table(tw_data: dict) -> str:
    """Render P5 / P50 / P95 terminal wealth as an HTML table (portfolios as rows)."""
    portfolios = tw_data.get("portfolios", [])
    p5s  = tw_data.get("p5",  [])
    p50s = tw_data.get("p50", [])
    p95s = tw_data.get("p95", [])
    if not portfolios:
        return '<p style="color:#999;font-style:italic;">No projection data available.</p>'
    th = (
        "<th>Portfolio</th>"
        "<th>P5 — Pessimistic</th>"
        "<th>P50 — Median</th>"
        "<th>P95 — Optimistic</th>"
    )
    body = ""
    for i, name in enumerate(portfolios):
        stripe = ' style="background:#f8f9fa"' if i % 2 == 1 else ""
        p5  = f"${p5s[i]:,.0f}"  if i < len(p5s)  else "—"
        p50 = f"${p50s[i]:,.0f}" if i < len(p50s) else "—"
        p95 = f"${p95s[i]:,.0f}" if i < len(p95s) else "—"
        body += f'<tr{stripe}><td><strong>{name}</strong></td><td>{p5}</td><td>{p50}</td><td>{p95}</td></tr>'
    return (
        f'<div class="ra-table-wrap">'
        f'<table class="ra-table">'
        f'<thead><tr>{th}</tr></thead>'
        f'<tbody>{body}</tbody>'
        f'</table></div>'
    )


def _md_to_html(text: str) -> str:
    return _md_render(text)


def _build_holdings_blurb(rec_portfolio: dict, holdings_rows: list[dict]) -> str:
    """
    Generate a brief allocation description for the Recommended Holdings tab.
    Returns an empty string if data is missing or malformed.
    """
    if not rec_portfolio or not holdings_rows:
        return ""
    try:
        label = rec_portfolio["label"]
        ret   = f"{rec_portfolio['stats']['ret']:.1%}"
        vol   = f"{rec_portfolio['stats']['vol']:.1%}"
        prob  = f"{rec_portfolio['goal_probability']:.1%}"

        top3 = holdings_rows[:3]
        top3_str = ", ".join(
            f"<strong>{r['Ticker']}</strong> ({r['Weight']})" for r in top3
        )
        top3_pct = sum(float(r["Weight"].rstrip("%")) for r in top3)

        return (
            f'<p style="color:#2c3e50;line-height:1.7;margin:0 0 16px 0;">'
            f'The <strong>{label}</strong> targets an expected annual return of '
            f'<strong>{ret}</strong> with annualised volatility of <strong>{vol}</strong>, '
            f'giving a <strong>{prob}</strong> probability of meeting your goal. '
            f'The top three positions — {top3_str} — together represent '
            f'<strong>{top3_pct:.0f}%</strong> of the portfolio.'
            f'</p>'
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return ""


def _short_portfolio_name(label: str) -> str:
    lo = label.lower()
    if "preserv" in lo or "conserv" in lo: return "Conservative"
    if "recommend" in lo:                   return "Recommended"
    if "aggress" in lo or "growth" in lo:   return "Aggressive"
    return label


def _portfolio_color(label: str, idx: int) -> str:
    """Map a portfolio label to its brand colour (PRD §3.2.2)."""
    lo = label.lower()
    if "conserv" in lo or "preserv" in lo:  return "#3D5A80"
    if "recommend" in lo:                    return "#81B29A"
    if "aggress" in lo or "growth" in lo:    return "#E07A5F"
    return ("#3D5A80", "#81B29A", "#E07A5F")[idx % 3]



def _build_css_bar_chart(rows: list[dict], title: str, group_key: str = "Metric") -> str:
    """
    Pure CSS horizontal bar chart — no JS, no Plotly.

    rows       : list of dicts, first key = group_key, remaining keys = portfolio names.
    title      : chart heading.
    group_key  : name of the first column ("Metric" or "Scenario").

    Each group shows one horizontal bar per portfolio, scaled to the group's max value.
    Bar width uses inline style="width:XX%" so no JS is needed.
    """
    if not rows:
        return ""

    portfolio_names = [k for k in rows[0].keys() if k != group_key]

    # ── Legend ────────────────────────────────────────────────────────────
    legend_items = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:5px;'
        f'font-size:0.82em;color:#2c3e50;">'
        f'<span style="display:inline-block;width:10px;height:10px;'
        f'background:{_portfolio_color(n, i)};border-radius:2px;"></span>{n}</span>'
        for i, n in enumerate(portfolio_names)
    )
    legend_html = (
        f'<div style="display:flex;flex-wrap:wrap;gap:14px;margin-bottom:14px;">'
        f'{legend_items}</div>'
    )

    # ── Metric groups ─────────────────────────────────────────────────────
    groups_html = ""
    for row in rows:
        metric = row[group_key]

        # Parse raw values to float for scaling
        num_vals: dict[str, float] = {}
        for name in portfolio_names:
            raw = str(row.get(name, "0"))
            try:
                num_vals[name] = float(raw.rstrip("%").strip())
            except ValueError:
                num_vals[name] = 0.0

        is_loss_metric = any(v < 0 for v in num_vals.values())
        max_val        = max(abs(v) for v in num_vals.values()) or 1.0
        metric_color   = "#c0392b" if is_loss_metric else "#4A6B8A"

        bars_html = ""
        for i, name in enumerate(portfolio_names):
            color     = _portfolio_color(name, i)
            pct       = (abs(num_vals[name]) / max_val) * 86   # cap at 86% so label fits
            display   = row.get(name, "")
            val_color = "#c0392b" if num_vals[name] < 0 else "#2c3e50"
            bars_html += (
                f'<div style="display:flex;align-items:center;margin-bottom:5px;">'
                f'<div style="width:160px;font-size:0.8em;color:#5d6d7e;'
                f'text-align:right;padding-right:10px;flex-shrink:0;'
                f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{_short_portfolio_name(name)}</div>'
                f'<div style="flex:1;background:#eef2f7;border-radius:3px;height:20px;overflow:hidden;">'
                f'<div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:3px;"></div>'
                f'</div>'
                f'<div style="width:60px;font-size:0.82em;color:{val_color};'
                f'padding-left:8px;text-align:right;flex-shrink:0;font-weight:600;">{display}</div>'
                f'</div>'
            )

        groups_html += (
            f'<div style="margin-bottom:18px;">'
            f'<div style="font-size:0.87em;font-weight:600;color:{metric_color};'
            f'margin-bottom:7px;padding-bottom:3px;border-bottom:1px solid #E8EDF2;">'
            f'{metric}</div>'
            f'{bars_html}'
            f'</div>'
        )

    return (
        f'<div style="background:#fafbfc;border:1px solid #e9ecef;'
        f'border-radius:8px;padding:16px 20px;margin-bottom:24px;">'
        f'<div style="font-size:0.95em;font-weight:700;color:#4A6B8A;margin-bottom:12px;">'
        f'{title}</div>'
        f'{legend_html}'
        f'{groups_html}'
        f'</div>'
    )


def _build_css_pie_chart(holdings_rows: list[dict], title: str) -> str:
    """
    SVG pie chart with leader lines for portfolio holdings allocation.
    Slices ≥ 3% get an individual leader-line label; smaller slices appear
    in a compact legend row below the chart.
    """
    if not holdings_rows:
        return ""

    PALETTE = [
        "#7B9DB8", "#8CB4A0", "#C98B7A", "#C5B08A", "#A096BB",
        "#7AABA8", "#C4A87C", "#8FA8C0", "#BA8A96", "#91A887",
    ]

    parsed: list[tuple[str, float]] = []
    for row in holdings_rows:
        try:
            w = float(str(row.get("Weight", "0%")).rstrip("%").strip())
        except ValueError:
            w = 0.0
        parsed.append((row.get("Ticker", ""), w))

    total    = sum(w for _, w in parsed) or 100.0
    top10    = parsed[:10]
    top10_w  = sum(w for _, w in top10)
    others_w = max(0.0, total - top10_w)

    items  = list(top10)
    colors = list(PALETTE[:len(items)])
    if others_w > 0.5:
        items.append(("Others", others_w))
        colors.append("#95A5A6")

    # ── SVG geometry ──────────────────────────────────────────────────────
    CX, CY, R       = 280, 210, 130
    LINE_START_R     = R + 10
    LINE_END_R       = R + 38
    ELBOW_LEN        = 42
    MIN_LABEL_PCT    = 0.0

    half_pi = math.pi / 2
    slices_svg: list[str] = []
    labels_svg: list[str] = []
    small_legend: list[tuple[str, float, str]] = []

    cumulative = 0.0
    for (ticker, weight), color in zip(items, colors):
        pct         = weight
        start_angle = (cumulative / total) * 2 * math.pi - half_pi
        end_angle   = ((cumulative + weight) / total) * 2 * math.pi - half_pi
        mid_angle   = (start_angle + end_angle) / 2

        # Arc path
        x1 = CX + R * math.cos(start_angle)
        y1 = CY + R * math.sin(start_angle)
        x2 = CX + R * math.cos(end_angle)
        y2 = CY + R * math.sin(end_angle)
        large_arc = 1 if (weight / total) > 0.5 else 0
        d = (f"M {CX:.1f},{CY:.1f} L {x1:.1f},{y1:.1f} "
             f"A {R},{R} 0 {large_arc},1 {x2:.1f},{y2:.1f} Z")
        slices_svg.append(
            f'<path d="{d}" fill="{color}" stroke="white" stroke-width="2.5"/>'
        )

        if pct >= MIN_LABEL_PCT:
            # Radial line out then horizontal elbow
            lx1 = CX + LINE_START_R * math.cos(mid_angle)
            ly1 = CY + LINE_START_R * math.sin(mid_angle)
            lx2 = CX + LINE_END_R   * math.cos(mid_angle)
            ly2 = CY + LINE_END_R   * math.sin(mid_angle)
            going_right  = math.cos(mid_angle) >= 0
            elbow_x      = lx2 + (ELBOW_LEN if going_right else -ELBOW_LEN)
            text_anchor  = "start" if going_right else "end"
            text_x       = elbow_x + (4 if going_right else -4)

            labels_svg.append(
                f'<polyline points="{lx1:.1f},{ly1:.1f} {lx2:.1f},{ly2:.1f} '
                f'{elbow_x:.1f},{ly2:.1f}" '
                f'fill="none" stroke="#b0bec5" stroke-width="1.2"/>'
                f'<circle cx="{lx1:.1f}" cy="{ly1:.1f}" r="2" fill="{color}"/>'
                # ticker name (bold)
                f'<text x="{text_x:.1f}" y="{ly2 - 5:.1f}" '
                f'text-anchor="{text_anchor}" '
                f'font-size="12" font-weight="600" '
                f'font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',sans-serif" '
                f'fill="#2c3e50">{ticker}</text>'
                # percentage (muted, smaller)
                f'<text x="{text_x:.1f}" y="{ly2 + 8:.1f}" '
                f'text-anchor="{text_anchor}" '
                f'font-size="10.5" '
                f'font-family="-apple-system,sans-serif" '
                f'fill="#7f8c8d">{pct:.1f}%</text>'
            )
        else:
            small_legend.append((ticker, pct, color))

        cumulative += weight

    # ── Assemble SVG ──────────────────────────────────────────────────────
    svg = (
        f'<svg width="100%" viewBox="0 0 560 420" '
        f'xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;margin:0 auto;max-width:580px;">'
        f'<defs>'
        f'<filter id="pie-shadow" x="-8%" y="-8%" width="116%" height="116%">'
        f'<feDropShadow dx="0" dy="2" stdDeviation="4" flood-opacity="0.13"/>'
        f'</filter>'
        f'</defs>'
        f'<g filter="url(#pie-shadow)">{"".join(slices_svg)}</g>'
        f'{"".join(labels_svg)}'
        f'</svg>'
    )

    return (
        f'<div style="background:#fafbfc;border:1px solid #e9ecef;'
        f'border-radius:8px;padding:16px 20px;margin-bottom:24px;">'
        f'<div style="font-size:0.95em;font-weight:700;color:#4A6B8A;margin-bottom:12px;">'
        f'{title}</div>'
        f'{svg}'
        f'</div>'
    )


def _build_css_terminal_wealth_chart(
    tw_data: dict, goal_amount: float, title: str
) -> str:
    """
    Pure CSS horizontal bar chart for P5 / P50 / P95 terminal wealth.
    Rows = percentile bands; bars = one per portfolio (coloured by brand colour).
    An orange goal-amount marker is rendered as an absolutely positioned thin bar.
    """
    portfolios = tw_data.get("portfolios", [])
    p5s  = tw_data.get("p5",  [])
    p50s = tw_data.get("p50", [])
    p95s = tw_data.get("p95", [])
    if not portfolios:
        return ""

    all_vals = [v for vals in (p5s, p50s, p95s) for v in vals]
    max_val  = max(all_vals) if all_vals else 1.0

    # Goal marker: position as % of bar area (max 86%)
    goal_pct = min((goal_amount / max_val) * 86, 86) if goal_amount > 0 and max_val > 0 else 0

    # Legend
    legend_html = (
        f'<div style="display:flex;flex-wrap:wrap;gap:14px;margin-bottom:14px;">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;'
            f'font-size:0.82em;color:#2c3e50;">'
            f'<span style="display:inline-block;width:10px;height:10px;'
            f'background:{_portfolio_color(n, i)};border-radius:2px;"></span>{n}</span>'
            for i, n in enumerate(portfolios)
        )
        + f'</div>'
    )

    # Goal annotation row
    goal_note = (
        f'<div style="font-size:0.8em;color:#C9956C;margin-bottom:10px;">'
        f'<span style="display:inline-block;width:14px;height:2px;background:#C9956C;'
        f'vertical-align:middle;margin-right:4px;"></span>'
        f'Orange marker = Goal: ${goal_amount:,.0f}</div>'
    ) if goal_amount > 0 else ""

    # Percentile groups
    groups_html = ""
    for pname, pvals in [
        ("P5 — Pessimistic", p5s),
        ("P50 — Median",     p50s),
        ("P95 — Optimistic", p95s),
    ]:
        bars_html = ""
        for i, name in enumerate(portfolios):
            if i >= len(pvals):
                continue
            color   = _portfolio_color(name, i)
            val     = pvals[i]
            bar_pct = (val / max_val) * 86
            goal_marker = (
                f'<div style="position:absolute;left:{goal_pct:.1f}%;top:0;'
                f'height:100%;width:2px;background:#C9956C;opacity:0.85;"></div>'
            ) if goal_pct > 0 else ""
            bars_html += (
                f'<div style="display:flex;align-items:center;margin-bottom:5px;">'
                f'<div style="width:160px;font-size:0.8em;color:#5d6d7e;text-align:right;'
                f'padding-right:10px;flex-shrink:0;white-space:nowrap;overflow:hidden;'
                f'text-overflow:ellipsis;">{_short_portfolio_name(name)}</div>'
                f'<div style="flex:1;background:#eef2f7;border-radius:3px;height:20px;'
                f'overflow:hidden;position:relative;">'
                f'<div style="width:{bar_pct:.1f}%;height:100%;background:{color};'
                f'border-radius:3px;"></div>'
                f'{goal_marker}'
                f'</div>'
                f'<div style="width:88px;font-size:0.82em;color:#2c3e50;padding-left:8px;'
                f'text-align:right;flex-shrink:0;font-weight:600;">${val:,.0f}</div>'
                f'</div>'
            )

        groups_html += (
            f'<div style="margin-bottom:18px;">'
            f'<div style="font-size:0.87em;font-weight:600;color:#4A6B8A;'
            f'margin-bottom:7px;padding-bottom:3px;border-bottom:1px solid #E8EDF2;">'
            f'{pname}</div>'
            f'{bars_html}'
            f'</div>'
        )

    return (
        f'<div style="background:#fafbfc;border:1px solid #e9ecef;'
        f'border-radius:8px;padding:16px 20px;margin-bottom:24px;">'
        f'<div style="font-size:0.95em;font-weight:700;color:#4A6B8A;margin-bottom:8px;">'
        f'{title}</div>'
        f'{goal_note}'
        f'{legend_html}'
        f'{groups_html}'
        f'</div>'
    )


def _build_comparison_blurb(portfolios: list[dict]) -> str:
    """
    Auto-generate a 3-sentence risk/reward summary from the raw _portfolios list.
    Returns an empty string if data is missing or malformed.
    """
    if len(portfolios) < 3:
        return ""
    try:
        cons, rec, agg = portfolios[0], portfolios[1], portfolios[2]

        def _fmt(p: dict) -> tuple[str, str, str, str]:
            """Return (label, ret%, vol%, goal_prob%) strings."""
            label = p["label"]
            ret   = f"{p['stats']['ret']:.1%}"
            vol   = f"{p['stats']['vol']:.1%}"
            prob  = f"{p['goal_probability']:.1%}"
            return label, ret, vol, prob

        cl, cr, cv, cp = _fmt(cons)
        rl, rr, rv, rp = _fmt(rec)
        al, ar, av, ap = _fmt(agg)

        lines = [
            f'<p style="color:#2c3e50;line-height:1.7;margin:16px 0 6px 0;">'
            f'<strong>{cl}</strong> prioritises capital safety with an expected return of '
            f'<strong>{cr}</strong> and volatility of <strong>{cv}</strong>, '
            f'giving a <strong>{cp}</strong> probability of meeting your goal.'
            f'</p>',

            f'<p style="color:#2c3e50;line-height:1.7;margin:0 0 6px 0;">'
            f'<strong>{rl}</strong> strikes a balance between growth and risk — '
            f'expected return <strong>{rr}</strong>, volatility <strong>{rv}</strong>, '
            f'and a goal probability of <strong>{rp}</strong>.'
            f'</p>',

            f'<p style="color:#2c3e50;line-height:1.7;margin:0 0 20px 0;">'
            f'<strong>{al}</strong> maximises return potential at <strong>{ar}</strong> '
            f'but accepts higher volatility (<strong>{av}</strong>), '
            f'raising goal probability to <strong>{ap}</strong> at the cost of wider outcome swings.'
            f'</p>',
        ]
        return "".join(lines)
    except (KeyError, IndexError, TypeError):
        return ""


def _render_plan_html(
    client_profile: ClientProfile,
    adapted: dict,
    profile_summary: str,
) -> str:
    """
    Render the complete investment plan as a single self-contained HTML string.

    Visual tabs are implemented in pure HTML/CSS/JS — no Gradio nested Tabs.
    Gradio sees exactly one gr.HTML component; the tab switching is DOM-only.

    Plotly CDN is included once (on the first chart).  Charts inside hidden
    panels render at 0×0 initially; Plotly.Plots.resize() is called whenever
    a panel is made visible so the chart fills its container.
    """
    # ── Collect data ──────────────────────────────────────────────────────
    profile_card    = _build_profile_card(client_profile, profile_summary)
    comparison_rows = adapted.get("comparison_rows", [])
    holdings_rows   = adapted.get("holdings_rows",   [])
    scenario_rows   = adapted.get("scenario_rows",   [])
    tw_data         = adapted.get("terminal_wealth_data", {})
    recommendation  = adapted.get("advisor_recommendation", "") or ""

    # ── HTML tables ───────────────────────────────────────────────────────
    comparison_table = _rows_to_html_table(comparison_rows)
    holdings_table   = _rows_to_html_table(holdings_rows)
    scenario_table   = _rows_to_html_table(scenario_rows)

    # ── Recommendation text: Markdown → HTML (3b-5) ──────────────────────
    rec_body = (
        f'<div style="background:#f3f5f2;padding:20px;border-radius:8px;'
        f'border-left:4px solid #A3B19B;line-height:1.7;">'
        f'{_md_to_html(recommendation)}</div>'
        if recommendation else
        '<p style="color:#999;font-style:italic;">No recommendation available.</p>'
    )

    # ── CSS charts + text blurbs ──────────────────────────────────────────
    raw_portfolios    = adapted.get("_portfolios", [])
    comparison_blurb  = _build_comparison_blurb(raw_portfolios)
    rec_portfolio     = raw_portfolios[1] if len(raw_portfolios) > 1 else {}
    holdings_blurb    = _build_holdings_blurb(rec_portfolio, holdings_rows)
    goal_amt          = client_profile.goal_amount if client_profile else 0.0

    comparison_chart  = _build_css_bar_chart(
        comparison_rows, "Portfolio Comparison — Key Metrics", group_key="Metric",
    )
    holdings_chart    = _build_css_pie_chart(
        holdings_rows, "Recommended Portfolio — Holdings Allocation",
    )
    tw_chart          = _build_css_terminal_wealth_chart(
        tw_data, goal_amt, "Terminal Wealth Projections (P5 / P50 / P95)",
    )
    scenario_chart    = _build_css_bar_chart(
        scenario_rows, "Goal Achievement Probability by Scenario", group_key="Scenario",
    )

    # ── Terminal wealth table + interpretation text (3b-2) ───────────────
    tw_table = _build_terminal_wealth_table(tw_data)

    tw_portfolios = tw_data.get("portfolios", [])
    tw_p5         = tw_data.get("p5",  [])
    tw_p50        = tw_data.get("p50", [])
    tw_p95        = tw_data.get("p95", [])
    horizon       = client_profile.horizon_years if client_profile else 0
    goal          = client_profile.goal_amount   if client_profile else 0

    if tw_portfolios and len(tw_p50) > 1:
        rec_name = tw_portfolios[1]
        med_val  = tw_p50[1]
        pes_val  = tw_p5[1]  if len(tw_p5)  > 1 else 0
        opt_val  = tw_p95[1] if len(tw_p95) > 1 else 0
        goal_rel = (
            f", which would <strong>{'exceed' if med_val >= goal else 'fall short of'}"
            f" your ${goal:,.0f} target</strong>"
            if goal else ""
        )
        tw_interp = (
            f'<p style="color:#2c3e50;line-height:1.7;margin:16px 0 6px 0;">'
            f'Under the <strong>median scenario (P50)</strong>, the <strong>{rec_name}</strong> '
            f'is projected to reach <strong>${med_val:,.0f}</strong> after {horizon} years'
            f'{goal_rel}.'
            f'</p>'
            f'<p style="color:#5d6d7e;line-height:1.7;margin:0 0 20px 0;">'
            f'In an optimistic market (P95) this could grow to <strong>${opt_val:,.0f}</strong>; '
            f'in a stress scenario (P5) it may reach <strong>${pes_val:,.0f}</strong>. '
            f'The scenario table below shows how your goal probability shifts under '
            f'market shocks and contribution changes.'
            f'</p>'
        )
    else:
        tw_interp = ""

    # ── Per-tab panel content ─────────────────────────────────────────────
    p1 = f'<h3 class="ra-section-title">📋 Investment Profile</h3>{profile_card}'
    p2 = (
        f'<h3 class="ra-section-title">📊 Portfolio Comparison</h3>'
        f'{comparison_table}'
        f'{comparison_chart}'
        f'{comparison_blurb}'
    )
    p3 = (
        f'<h3 class="ra-section-title">📂 Recommended Holdings</h3>'
        f'{holdings_blurb}'
        f'{holdings_chart}'
        f'{holdings_table}'
    )
    p4 = (
        f'<h3 class="ra-section-title">📈 Wealth Projections &amp; Scenarios</h3>'
        f'{tw_chart}'
        f'{tw_table}'
        f'{tw_interp}'
        f'<h4 style="color:#4A6B8A;margin:20px 0 10px 0;font-size:0.95em;">Stress-Test Scenarios</h4>'
        f'{scenario_chart}'
        f'{scenario_table}'
    )
    p5 = (
        f'<h3 class="ra-section-title">💡 Advisor Recommendation</h3>'
        f'{rec_body}'
    )

    # ── Assemble tabbed HTML (pure CSS tabs — no JS) ─────────────────────
    # Radio inputs + CSS :checked selector drives tab switching.
    # All inputs, the tab-bar, and the panels are siblings so the ~ combinator works.
    return f"""\
<div id="ra-plan-root" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; max-width:100%; line-height:1.5;">

<style>
  /* All panels hidden by default */
  #ra-plan-root .ra-panel {{ display: none; }}

  /* Show the panel whose radio is checked */
  #ra-t1:checked ~ #ra-p1 {{ display: block; }}
  #ra-t2:checked ~ #ra-p2 {{ display: block; }}
  #ra-t3:checked ~ #ra-p3 {{ display: block; }}
  #ra-t4:checked ~ #ra-p4 {{ display: block; }}
  #ra-t5:checked ~ #ra-p5 {{ display: block; }}

  /* Tab bar */
  #ra-plan-root .ra-tab-bar {{
    display: flex;
    border-bottom: 2px solid #dee2e6;
    margin-bottom: 20px;
    flex-wrap: wrap;
    background: #f8f9fa;
    border-radius: 8px 8px 0 0;
    padding: 6px 6px 0 6px;
    gap: 2px;
  }}

  /* Tab labels */
  #ra-plan-root .ra-tab-btn {{
    padding: 9px 16px;
    cursor: pointer;
    font-size: 0.88em;
    color: #5d6d7e;
    border-bottom: 3px solid transparent;
    margin-bottom: -2px;
    border-radius: 6px 6px 0 0;
    transition: color 0.15s, background 0.15s, border-color 0.15s;
    white-space: nowrap;
    user-select: none;
  }}
  #ra-plan-root .ra-tab-btn:hover {{
    color: #4A6B8A;
    background: #E8EDF2;
  }}

  /* Active label: highlight when its radio is checked */
  #ra-t1:checked ~ .ra-tab-bar label[for="ra-t1"],
  #ra-t2:checked ~ .ra-tab-bar label[for="ra-t2"],
  #ra-t3:checked ~ .ra-tab-bar label[for="ra-t3"],
  #ra-t4:checked ~ .ra-tab-bar label[for="ra-t4"],
  #ra-t5:checked ~ .ra-tab-bar label[for="ra-t5"] {{
    color: #4A6B8A;
    font-weight: 600;
    border-bottom: 3px solid #4A6B8A;
    background: #ffffff;
  }}

  #ra-plan-root .ra-panel {{
    padding: 12px 0 24px 0;
    min-height: 200px;
  }}

  /* Section headings inside panels */
  #ra-plan-root .ra-section-title {{
    font-size: 1.05em;
    font-weight: 700;
    color: #4A6B8A;
    border-bottom: 2px solid #4A6B8A;
    padding-bottom: 6px;
    margin: 0 0 16px 0;
  }}

  /* Styled data table */
  #ra-plan-root .ra-table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 0.9em;
    margin-bottom: 24px;
  }}
  #ra-plan-root .ra-table th {{
    padding: 9px 12px;
    border: 1px solid #dee2e6;
    background: #E8EDF2;
    color: #4A6B8A;
    font-weight: 600;
    text-align: left;
    white-space: nowrap;
  }}
  #ra-plan-root .ra-table td {{
    padding: 8px 12px;
    border: 1px solid #dee2e6;
  }}
  #ra-plan-root .ra-table tr:nth-child(even) td {{
    background: #f8f9fa;
  }}
  #ra-plan-root .ra-table-wrap {{
    overflow-x: auto;
    margin-bottom: 24px;
  }}
</style>

<!-- Hidden radio inputs — must be siblings of .ra-tab-bar and .ra-panel -->
<input type="radio" name="ra-tabs" id="ra-t1" checked style="display:none">
<input type="radio" name="ra-tabs" id="ra-t2" style="display:none">
<input type="radio" name="ra-tabs" id="ra-t3" style="display:none">
<input type="radio" name="ra-tabs" id="ra-t4" style="display:none">
<input type="radio" name="ra-tabs" id="ra-t5" style="display:none">

<div class="ra-tab-bar">
  <label for="ra-t1" class="ra-tab-btn">📋 Profile Summary</label>
  <label for="ra-t2" class="ra-tab-btn">📊 Portfolio Comparison</label>
  <label for="ra-t3" class="ra-tab-btn">📂 Recommended Holdings</label>
  <label for="ra-t4" class="ra-tab-btn">📈 Projections &amp; Scenarios</label>
  <label for="ra-t5" class="ra-tab-btn">💡 Advisor Recommendation</label>
</div>

<div class="ra-panel" id="ra-p1">{p1}</div>
<div class="ra-panel" id="ra-p2">{p2}</div>
<div class="ra-panel" id="ra-p3">{p3}</div>
<div class="ra-panel" id="ra-p4">{p4}</div>
<div class="ra-panel" id="ra-p5">{p5}</div>

</div>"""


# ── Event handlers ────────────────────────────────────────────────────────────

def handle_send(
    user_msg: str,
    chat_hist: list[dict],
    chat_inst: RoboAdvisorChat,
    slot_st: dict,
):
    """Handle Send button / Enter key press in Tab 1."""
    if not user_msg.strip():
        return (
            "",
            chat_hist,
            slot_st,
            _render_slot_progress(slot_st),
            gr.update(interactive=False, variant="secondary", value="Generate My Plan"),
        )

    reply, new_hist, new_slots, is_complete = chat_inst.respond(user_msg, chat_hist)

    btn_update = gr.update(
        interactive=is_complete,
        variant="primary" if is_complete else "secondary",
        value="Generate My Plan",
    )
    return "", new_hist, new_slots, _render_slot_progress(new_slots), btn_update


def _run_pipeline(profile_summary: str):
    """
    Shared pipeline execution: parse profile → run crew → adapt output.
    Returns (client_profile, adapted, error_str).
    error_str is empty on success.
    """
    try:
        client_profile = parse_client_profile(profile_summary)
        result = run_backoffice_pipeline(profile_summary, client_profile)
        adapted = adapt_pipeline_output(result)
        return client_profile, adapted, ""
    except Exception:
        return None, None, traceback.format_exc()


def _gen_loading(profile_summary: str, btn_label: str = "Generating…"):
    """6-item tuple: loading / in-progress state for generator outputs."""
    return (
        gr.update(interactive=False, value=btn_label, variant="secondary"),
        gr.update(value=_loading_html()),
        gr.update(visible=False),
        None,
        profile_summary,
        gr.update(value=""),
    )


def _gen_error(profile_summary: str, detail: str):
    """6-item tuple: error state for generator outputs."""
    return (
        gr.update(interactive=False, value="Generation Failed", variant="secondary"),
        gr.update(value=_error_html(detail)),
        gr.update(visible=True),
        None,
        profile_summary,
        gr.update(value=""),
    )


def handle_generate(
    chat_inst: RoboAdvisorChat,
    _pipeline_result_st,
    _profile_summary_st,
):
    """
    Generator handler for 'Generate My Plan' button.

    Outputs (6 items, order must match _gen_outputs):
        generate_btn, plan_status, retry_btn,
        pipeline_result_state, client_profile_summary_state,
        plan_content
    """
    profile_summary = getattr(chat_inst, "profile_summary", None) or ""
    print(f"\n[handle_generate] Starting. Profile length: {len(profile_summary)}")

    yield _gen_loading(profile_summary)

    # Run the blocking crew.kickoff() call in a background thread so the
    # generator can keep yielding heartbeats.  Without this, the generator
    # stalls between Yield 1 and Yield 2 for several minutes, which lets
    # Gradio's WebSocket heartbeat time out and the browser freeze.
    _result: dict = {}
    _done = threading.Event()

    def _worker():
        cp, ad, e = _run_pipeline(profile_summary)
        _result.update(client_profile=cp, adapted=ad, err=e)
        _done.set()

    threading.Thread(target=_worker, daemon=True).start()
    print("[handle_generate] Pipeline thread started, yielding heartbeats...")

    while not _done.wait(timeout=5.0):
        yield _gen_loading(profile_summary, "Analyzing your profile… please wait ⏳")

    client_profile = _result.get("client_profile")
    adapted        = _result.get("adapted")
    err            = _result.get("err", "")
    print(f"[handle_generate] Pipeline done. Error: {bool(err)}")

    if err:
        print(f"[handle_generate] Error:\n{err}")
        yield _gen_error(profile_summary, err)
        return

    try:
        print("[handle_generate] Rendering plan HTML...")
        plan_html = _render_plan_html(client_profile, adapted, profile_summary)
        print(f"[handle_generate] Plan HTML built ({len(plan_html)} chars). Yielding.")
    except Exception:
        post_err = traceback.format_exc()
        print(f"[handle_generate] Render error:\n{post_err}")
        yield _gen_error(profile_summary, post_err)
        return

    yield (
        gr.update(interactive=False,
                  value="✓ Plan Ready — click 'Your Investment Plan' tab →",
                  variant="secondary"),
        gr.update(value=""),
        gr.update(visible=False),
        adapted,
        profile_summary,
        gr.update(value=plan_html),
    )
    print("[handle_generate] Done.")


def handle_retry(
    profile_summary: str,
    _pipeline_result_st,
):
    """
    Generator handler for the Retry button.

    Outputs (4 items, order must match _retry_outputs):
        plan_status, retry_btn, pipeline_result_state, plan_content
    """
    profile_summary = profile_summary or ""
    print(f"\n[handle_retry] Starting. Profile length: {len(profile_summary)}")

    yield (
        gr.update(value=_loading_html()),
        gr.update(visible=False),
        None,
        gr.update(value=""),
    )

    # Same threading pattern as handle_generate
    _result: dict = {}
    _done = threading.Event()

    def _worker():
        cp, ad, e = _run_pipeline(profile_summary)
        _result.update(client_profile=cp, adapted=ad, err=e)
        _done.set()

    threading.Thread(target=_worker, daemon=True).start()
    print("[handle_retry] Pipeline thread started, yielding heartbeats...")

    while not _done.wait(timeout=5.0):
        yield (
            gr.update(value=_loading_html()),
            gr.update(visible=False),
            None,
            gr.update(value=""),
        )

    client_profile = _result.get("client_profile")
    adapted        = _result.get("adapted")
    err            = _result.get("err", "")
    print(f"[handle_retry] Pipeline done. Error: {bool(err)}")

    if err:
        print(f"[handle_retry] Error:\n{err}")
        yield (
            gr.update(value=_error_html(err)),
            gr.update(visible=True),
            None,
            gr.update(value=""),
        )
        return

    try:
        plan_html = _render_plan_html(client_profile, adapted, profile_summary)
        print(f"[handle_retry] Plan HTML built ({len(plan_html)} chars). Yielding.")
    except Exception:
        post_err = traceback.format_exc()
        print(f"[handle_retry] Render error:\n{post_err}")
        yield (
            gr.update(value=_error_html(post_err)),
            gr.update(visible=True),
            None,
            gr.update(value=""),
        )
        return

    yield (
        gr.update(value=""),
        gr.update(visible=False),
        adapted,
        gr.update(value=plan_html),
    )
    print("[handle_retry] Done.")


# ── Mock pipeline data (for handle_mock_generate) ────────────────────────────

_MOCK_TOOL_OUTPUT = """\
=== Efficient Frontier — Three Portfolio Options ===
Client Parameters: $80,000 initial | $1,200/month | 25-year horizon | $1,500,000 goal

── Capital Preservation, Lower Volatility (cash=50%) ──
  Top Holdings:
  RTX: 20.0% | WMT: 14.1% | META: 13.7% | MCD: 12.8% | WM: 12.3% | ABBV: 6.1% | PGR: 4.1% | COST: 3.4% | NEE: 2.9% | PM: 2.7%
  Performance (annualized):
    Expected Return : 9.30%
    Volatility      : 6.21%
    Sharpe Ratio    : 0.85
    Typical Bad-Year Drawdown: -7.9%
  Goal Simulation ($1,500,000 over 25 yrs):
    Base probability: 80.3%
    Terminal wealth — P5: $1,139,330 | P50: $2,144,405 | P95: $4,190,478
  Stress Scenarios:
    Market drop 20% : 75.1%
    Delay 5 years   : 96.0%
    Monthly -$200   : 67.0%
    Monthly +$200   : 84.3%

── Recommended Portfolio (cash=15%) ──
  Top Holdings:
  RTX: 20.0% | WMT: 14.1% | META: 13.7% | MCD: 12.8% | WM: 12.3% | ABBV: 6.1% | PGR: 4.1% | COST: 3.4% | NEE: 2.9% | PM: 2.7%
  Performance (annualized):
    Expected Return : 13.02%
    Volatility      : 10.55%
    Sharpe Ratio    : 0.85
    Typical Bad-Year Drawdown: -16.1%
  Goal Simulation ($1,500,000 over 25 yrs):
    Base probability: 90.1%
    Terminal wealth — P5: $1,187,956 | P50: $3,600,912 | P95: $11,810,134
  Stress Scenarios:
    Market drop 20% : 87.3%
    Delay 5 years   : 96.9%
    Monthly -$200   : 86.6%
    Monthly +$200   : 92.5%

── Growth Focus, Higher Volatility (cash=0%) ──
  Top Holdings:
  RTX: 20.0% | WMT: 14.1% | META: 13.7% | MCD: 12.8% | WM: 12.3% | ABBV: 6.1% | PGR: 4.1% | COST: 3.4% | NEE: 2.9% | PM: 2.7%
  Performance (annualized):
    Expected Return : 14.61%
    Volatility      : 12.41%
    Sharpe Ratio    : 0.85
    Typical Bad-Year Drawdown: -19.3%
  Goal Simulation ($1,500,000 over 25 yrs):
    Base probability: 90.9%
    Terminal wealth — P5: $1,206,920 | P50: $4,671,034 | P95: $21,040,780
  Stress Scenarios:
    Market drop 20% : 88.9%
    Delay 5 years   : 96.4%
    Monthly -$200   : 87.6%
    Monthly +$200   : 94.6%
"""

_MOCK_REPORT = """\
## Portfolio Comparison

All three options share the same underlying risky portfolio (max-Sharpe tangency). They differ only in how much cash (earning 4% risk-free) is blended in.

| Metric | Conservative (50% cash) | Recommended (15% cash) | Aggressive (0% cash) |
|--------|------------------------|------------------------|----------------------|
| Expected Annual Return | 9.3% | 13.0% | 14.6% |
| Annual Volatility | 6.2% | 10.6% | 12.4% |
| Goal Probability (25 yrs) | 80.3% | 90.1% | 90.9% |
| Typical Bad-Year Drawdown | **-7.9%** | **-16.1%** | **-19.3%** |
| P5 Terminal Wealth | $1,139,330 | $1,187,956 | $1,206,920 |
| P50 Terminal Wealth | $2,144,405 | $3,600,912 | $4,671,034 |
| P95 Terminal Wealth | $4,190,478 | $11,810,134 | $21,040,780 |

## Recommended Holdings

The Recommended Portfolio allocates 85% to the risky sleeve and 15% to cash.

| Ticker | Weight |
|--------|--------|
| RTX | 20.0% |
| WMT | 14.1% |
| META | 13.7% |
| MCD | 12.8% |
| WM | 12.3% |
| ABBV | 6.1% |
| PGR | 4.1% |
| COST | 3.4% |
| NEE | 2.9% |
| PM | 2.7% |

## Trade-Off Narrative

Over 25 years, all three options very likely reach your $1,500,000 goal. Even in the worst 5% of market scenarios, you end up with $1.1–1.2M across all three options — the terminal wealth floor barely separates them. The choice between them is **not** about which option protects your wealth at year 25. It is about what you will experience along the way.

**Conservative** moves slowly. In a typically bad year you will see your account drop about **8%**. The cash sleeve cushions volatility and keeps the journey calm. The cost: your median outcome at year 25 ($2.1M) is roughly half that of the Aggressive option ($4.7M). You give up significant upside for a smoother ride.

**Aggressive** moves dramatically. In a typically bad year you may see drawdowns of **~19%**. The reward is roughly 5× more upside in good scenarios (P95: $21M vs $4.2M for Conservative). But this only works if you do not sell during the drops — a client who panics at a 19% drawdown and exits locks in the loss and never reaches the modelled outcome.

**Recommended** sits between both extremes, with roughly **16% drawdowns** in bad years and a $3.6M median outcome at year 25.

The upside spread is enormous (Aggressive P95 is 5× Conservative P95). The downside is similar across all three at 25 years. The honest question is: **which version of yourself are you investing for?** The version who can hold through a 20% drop, or the version who would need to act?

## Stress Test Scenarios

| Scenario | Conservative | Recommended | Aggressive |
|----------|-------------|-------------|------------|
| Market Drop 20% | 75.1% | 87.3% | 88.9% |
| Delay Retirement 5 Years | 96.0% | 96.9% | 96.4% |
| Monthly Contribution −$200 | 67.0% | 86.6% | 87.6% |
| Monthly Contribution +$200 | 84.3% | 92.5% | 94.6% |

At a 25-year horizon, goal probability differences across options are small in most scenarios. The exception is the contribution-reduction scenario, where Conservative's lower expected return makes it meaningfully more vulnerable.

## Personalised Recommendation

For a moderate-risk investor with a 25-year horizon, the **Recommended Portfolio** (15% cash) is the right anchor. All three options will very likely reach your $1,500,000 goal — goal probability is not the differentiator. What matters is whether you can emotionally sustain the journey.

The Recommended Portfolio's typical bad-year drawdown of approximately **16%** is manageable for most investors. If you are confident you can hold through that level of volatility without selling — because you have done it before, or because you understand the math — this portfolio gives you meaningfully better long-run outcomes than Conservative, at a fraction of the behavioural risk of Aggressive.

If you know from experience that even a 15–20% drawdown would cause you to act, choose Conservative. Its lower upside is the price of a smoother, more sustainable path.
"""

_MOCK_PROFILE_SUMMARY = (
    "PROFILE_SUMMARY:\n"
    "- time_horizon: 25 years\n"
    "- primary_goal: retirement\n"
    "- capital_and_contributions: $80,000 initial, $1,200/month\n"
    "- risk_tolerance: moderate\n"
    "- liquidity_needs: none\n"
)


def handle_mock_generate(_chat_inst, _pipeline_st, _profile_st):
    """
    Zero-API mock: verifies the full generator update path.
    Uses identical output structure as handle_generate.
    """
    import time
    print("\n[mock_generate] Starting...")
    yield _gen_loading(_MOCK_PROFILE_SUMMARY, "Generating (mock)…")

    time.sleep(1)

    mock_profile = ClientProfile(
        initial_wealth=80_000, monthly_contribution=1_200,
        horizon_years=25, goal_amount=1_500_000,
    )
    adapted = adapt_pipeline_output({
        "report_markdown":  _MOCK_REPORT,
        "tool_output_text": _MOCK_TOOL_OUTPUT,
        "client_profile":   mock_profile.model_dump(),
    })
    plan_html = _render_plan_html(mock_profile, adapted, _MOCK_PROFILE_SUMMARY)
    print(f"[mock_generate] Done. Plan HTML: {len(plan_html)} chars")

    yield (
        gr.update(interactive=False,
                  value="✓ Mock Plan Ready — click 'Your Investment Plan' tab →",
                  variant="secondary"),
        gr.update(value=""),
        gr.update(visible=False),
        adapted,
        _MOCK_PROFILE_SUMMARY,
        gr.update(value=plan_html),
    )


# ── Gradio layout ────────────────────────────────────────────────────────────

_CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto; }

/* Top-level Gradio tabs — broad selectors to override Soft theme */
.tab-nav button {
    background: transparent !important;
    color: #5d6d7e !important;
}
.tab-nav button.selected {
    background: #E8EDF2 !important;
    color: #4A6B8A !important;
    border-bottom: 3px solid #4A6B8A !important;
}
.tab-nav button:hover:not(.selected) {
    background: #E8EDF2 !important;
    color: #4A6B8A !important;
}
"""

with gr.Blocks(title="RoboAdvisor — AI Wealth Management") as demo:

    # ── Per-session state ──────────────────────────────────────────────────
    chat_instance_state          = gr.State(RoboAdvisorChat)
    slot_status_state            = gr.State(_initial_slot_status)
    pipeline_result_state        = gr.State(None)
    client_profile_summary_state = gr.State(None)

    # ── App header ─────────────────────────────────────────────────────────
    gr.Markdown(
        "# RoboAdvisor — AI Wealth Management\n"
        "*Personalised investment planning powered by multi-agent AI*"
    )

    with gr.Tabs(elem_id="main-tabs"):

        # ══════════════════════════════════════════════════════════════════
        # Tab 1: Investment Consultation
        # ══════════════════════════════════════════════════════════════════
        with gr.Tab("💬 Investment Consultation", id="chat"):
            with gr.Row(equal_height=False):

                # ── Left: chat area ────────────────────────────────────
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        value=[{"role": "assistant", "content": OPENING_MESSAGE}],
                        label="",
                        height=460,
                        show_label=False,
                        layout="bubble",
                        autoscroll=True,
                    )

                    with gr.Row():
                        msg_input = gr.Textbox(
                            placeholder="Type your message here...",
                            show_label=False,
                            scale=5,
                            container=False,
                            lines=1,
                            max_lines=4,
                        )
                        send_btn = gr.Button(
                            "Send",
                            scale=1,
                            variant="secondary",
                            min_width=80,
                        )

                    generate_btn = gr.Button(
                        "Generate My Plan",
                        interactive=False,
                        variant="secondary",
                        size="lg",
                        elem_id="generate-btn",
                    )
                    mock_test_btn = gr.Button(
                        "🧪 Quick Test (Mock — no API)",
                        variant="secondary",
                        size="sm",
                    )

                # ── Right: slot progress panel ─────────────────────────
                with gr.Column(scale=1, min_width=220):
                    gr.Markdown("### Profile Progress")
                    slot_progress = gr.HTML(
                        value=_render_slot_progress(_initial_slot_status())
                    )
                    gr.Markdown(
                        "<br>*Answer the advisor's questions to fill in all 5 profile slots.*"
                    )

        # ══════════════════════════════════════════════════════════════════
        # Tab 2: Your Investment Plan
        # ══════════════════════════════════════════════════════════════════
        with gr.Tab("📊 Your Investment Plan", id="plan"):

            # Status area: placeholder → loading spinner → cleared on success
            plan_status = gr.HTML(value=_placeholder_tab2())

            # Retry button: hidden until pipeline errors
            retry_btn = gr.Button(
                "🔄 Retry Analysis",
                variant="secondary",
                visible=False,
                size="lg",
            )

            # Single HTML component that receives the entire rendered plan.
            # No nested tabs, no gr.Dataframe, no gr.Plot.
            plan_content = gr.HTML(value="")

    # ── Wire up events ─────────────────────────────────────────────────────

    # Tab 1: chat
    _send_inputs  = [msg_input, chatbot, chat_instance_state, slot_status_state]
    _send_outputs = [msg_input, chatbot, slot_status_state, slot_progress, generate_btn]

    send_btn.click(fn=handle_send, inputs=_send_inputs, outputs=_send_outputs)
    msg_input.submit(fn=handle_send, inputs=_send_inputs, outputs=_send_outputs)

    # Generator outputs: 6 items only
    _gen_inputs  = [chat_instance_state, pipeline_result_state, client_profile_summary_state]
    _gen_outputs = [
        generate_btn,
        plan_status,
        retry_btn,
        pipeline_result_state,
        client_profile_summary_state,
        plan_content,
    ]

    generate_btn.click(
        fn=handle_generate,
        inputs=_gen_inputs,
        outputs=_gen_outputs,
    )

    mock_test_btn.click(
        fn=handle_mock_generate,
        inputs=_gen_inputs,
        outputs=_gen_outputs,
    )

    # Retry outputs: 4 items
    _retry_outputs = [
        plan_status,
        retry_btn,
        pipeline_result_state,
        plan_content,
    ]

    retry_btn.click(
        fn=handle_retry,
        inputs=[client_profile_summary_state, pipeline_result_state],
        outputs=_retry_outputs,
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="slate"),
        css=_CSS,
    )
