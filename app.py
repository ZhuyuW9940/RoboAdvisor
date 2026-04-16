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

import re
import threading
import traceback

import gradio as gr

from src.agents.client_profiler import (
    RoboAdvisorChat,
    OPENING_MESSAGE,
    SLOT_KEYS,
)
from main import run_backoffice_pipeline, parse_client_profile, ClientProfile
from src.utils.adapter import adapt_pipeline_output
from src.utils.chart_builder import (
    build_comparison_chart,
    build_allocation_pie,
    build_terminal_wealth_chart,
    build_scenario_chart,
)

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
        f'<div style="font-weight:600; color:#1a5276; margin-bottom:6px;">'
        f'Profile Progress: {collected}/{len(SLOT_KEYS)}</div>'
        f'<div style="background:#dce4ea; border-radius:6px; height:8px;">'
        f'<div style="background:#1a5276; width:{pct}%; height:8px; '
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
        '<div style="font-size:1.05em; font-weight:700; color:#1a5276; '
        'margin-bottom:12px; border-bottom:2px solid #1a5276; padding-bottom:6px;">'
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
    """Convert list-of-dicts to a styled HTML table string."""
    if not rows:
        return '<p style="color:#999; font-style:italic;">No data available.</p>'
    headers = list(rows[0].keys())
    th_cells = "".join(
        f'<th style="padding:8px 12px; border:1px solid #dee2e6; background:#f0f4f8; '
        f'color:#1a5276; font-weight:600; text-align:left; white-space:nowrap;">{h}</th>'
        for h in headers
    )
    body_rows = ""
    for i, row in enumerate(rows):
        bg = "#ffffff" if i % 2 == 0 else "#f8f9fa"
        cells = "".join(
            f'<td style="padding:8px 12px; border:1px solid #dee2e6; background:{bg};">'
            f'{row.get(h, "")}</td>'
            for h in headers
        )
        body_rows += f"<tr>{cells}</tr>"
    return (
        f'<div style="overflow-x:auto; margin-bottom:20px;">'
        f'<table style="border-collapse:collapse; width:100%; font-size:0.9em;">'
        f'<thead><tr>{th_cells}</tr></thead>'
        f'<tbody>{body_rows}</tbody>'
        f'</table></div>'
    )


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

    # ── Plotly figures ────────────────────────────────────────────────────
    comparison_fig = build_comparison_chart(comparison_rows)
    holdings_fig   = build_allocation_pie(holdings_rows)
    terminal_fig   = build_terminal_wealth_chart(
        tw_data, goal_amount=client_profile.goal_amount if client_profile else 0.0
    )
    scenario_fig   = build_scenario_chart(scenario_rows)

    # CDN included once on the first chart; all others reuse the same Plotly.
    comparison_chart_html = comparison_fig.to_html(full_html=False, include_plotlyjs="cdn")
    holdings_chart_html   = holdings_fig.to_html(full_html=False,   include_plotlyjs=False)
    terminal_chart_html   = terminal_fig.to_html(full_html=False,    include_plotlyjs=False)
    scenario_chart_html   = scenario_fig.to_html(full_html=False,    include_plotlyjs=False)

    # ── HTML tables ───────────────────────────────────────────────────────
    comparison_table = _rows_to_html_table(comparison_rows)
    holdings_table   = _rows_to_html_table(holdings_rows)
    scenario_table   = _rows_to_html_table(scenario_rows)

    # ── Recommendation text (safe HTML) ───────────────────────────────────
    rec_html = (
        recommendation
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
    rec_body = (
        f'<div style="background:#f0f9f0;padding:20px;border-radius:8px;'
        f'border-left:4px solid #2ecc71;line-height:1.7;">{rec_html}</div>'
        if rec_html else
        '<p style="color:#999;font-style:italic;">No recommendation available.</p>'
    )

    # ── Per-tab panel content ─────────────────────────────────────────────
    p1 = profile_card
    p2 = f"{comparison_table}{comparison_chart_html}"
    p3 = f"{holdings_table}{holdings_chart_html}"
    p4 = f"{terminal_chart_html}{scenario_table}{scenario_chart_html}"
    p5 = rec_body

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
    color: #1a5276;
    background: #eaf2f8;
  }}

  /* Active label: highlight when its radio is checked */
  #ra-t1:checked ~ .ra-tab-bar label[for="ra-t1"],
  #ra-t2:checked ~ .ra-tab-bar label[for="ra-t2"],
  #ra-t3:checked ~ .ra-tab-bar label[for="ra-t3"],
  #ra-t4:checked ~ .ra-tab-bar label[for="ra-t4"],
  #ra-t5:checked ~ .ra-tab-bar label[for="ra-t5"] {{
    color: #1a5276;
    font-weight: 600;
    border-bottom: 3px solid #1a5276;
    background: #ffffff;
  }}

  #ra-plan-root .ra-panel {{
    padding: 8px 0 16px 0;
    min-height: 200px;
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
Client Parameters: $100,000 initial | $1,000/month | 20-year horizon | $1,500,000 goal

── Capital Preservation (λ=8.0, cap=15%) ──
  Top Holdings:
  JNJ: 15.0% | PG: 14.2% | KO: 13.8% | VZ: 12.5% | MRK: 11.1% | PEP: 10.8%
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
  AAPL: 24.8% | MSFT: 22.1% | AMZN: 18.5% | GOOGL: 15.3% | META: 9.7%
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

_MOCK_REPORT = """\
## Trade-Off Narrative
High Growth accepts 15.9% more volatility for +26% goal probability vs Conservative.

## Personalised Recommendation
The Recommended Portfolio best fits a 20-year moderate-risk investor.
"""

_MOCK_PROFILE_SUMMARY = (
    "PROFILE_SUMMARY:\n"
    "- time_horizon: 20 years\n"
    "- primary_goal: retirement\n"
    "- capital_and_contributions: $100,000 initial, $1,000/month\n"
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
        initial_wealth=100_000, monthly_contribution=1_000,
        horizon_years=20, goal_amount=1_500_000,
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
"""

with gr.Blocks(title="RoboAdvisor — AI Wealth Management", css=_CSS) as demo:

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
        theme=gr.themes.Soft(primary_hue="blue"),
        css=_CSS,
    )
