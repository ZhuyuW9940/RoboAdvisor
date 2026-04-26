"""
Diagnostic script — isolate MC bugs.
Run from project root: python scripts/diagnose_mc.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.tools.quant_engine import (
    build_returns_matrix, optimize_portfolio,
    mc_goal_prob_bootstrap, TRADING_DAYS,
)

# ── 1. Load real data and get optimizer μ / σ ─────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/sp100_daily.csv")
returns   = build_returns_matrix(DATA_PATH)
_, stats, moments = optimize_portfolio(returns, risk_aversion=3.0, cap=0.25)

MU  = stats["ret"]   # annualized, capped at 15 %
SIG = stats["vol"]   # annualized

print(f"Optimizer: μ={MU:.3%}  σ={SIG:.3%}\n")
print("=" * 70)

# ── 2. Synthetic return builders ──────────────────────────────────────────────
N_HIST = TRADING_DAYS * 30   # 30 years of synthetic history → bootstrap pool

def make_df(mu_annual: float, sig_annual: float, seed: int = 42) -> tuple:
    """
    Single-asset synthetic daily returns with the exact desired annualized μ/σ.
    σ=0  → constant daily return so (1+r)^252 == 1+mu_annual exactly.
    σ>0  → N(mu_d, sig_d) where mu_d = mu/252, sig_d = sig/sqrt(252).
    Returns (DataFrame, weights array).
    """
    rng = np.random.default_rng(seed)
    if sig_annual == 0.0:
        daily = np.full(N_HIST, (1.0 + mu_annual) ** (1.0 / TRADING_DAYS) - 1.0)
    else:
        mu_d  = mu_annual / TRADING_DAYS
        sig_d = sig_annual / np.sqrt(TRADING_DAYS)
        daily = rng.normal(mu_d, sig_d, size=N_HIST)
    idx = pd.date_range("1990-01-01", periods=N_HIST, freq="B")
    df  = pd.DataFrame({"SYN": daily}, index=idx)
    w   = np.array([1.0])
    return df, w

# ── 3. Theoretical reference values ──────────────────────────────────────────
def det_terminal(W0: float, C: float, mu: float, T: int) -> float:
    """
    Correct σ=0 terminal wealth: monthly end-of-month compounding.
      W0  grows at (1+mu)^T  (annual compounding ≡ monthly with r_m=(1+mu)^(1/12)-1)
      C   is an ordinary annuity paid monthly
    """
    r_m = (1.0 + mu) ** (1.0 / 12) - 1.0
    n   = T * 12
    W   = W0 * (1.0 + r_m) ** n
    if r_m > 1e-12:
        W += C * ((1.0 + r_m) ** n - 1.0) / r_m
    return W

def theo_p50(W0: float, C: float, mu: float, sig: float, T: int) -> float:
    """
    Lognormal median:
      initial-wealth component  : W0  * exp(T*(μ - σ²/2))
      contribution component    : C*12 * (exp(T*(μ-σ²/2)) - 1) / (μ - σ²/2)
    """
    if sig == 0.0:
        return det_terminal(W0, C, mu, T)
    g = mu - sig ** 2 / 2.0
    init = W0 * np.exp(T * g)
    if abs(g) > 1e-10:
        cont = C * 12.0 * (np.exp(T * g) - 1.0) / g
    else:
        cont = C * 12.0 * T
    return init + cont

def theo_p5_p95(W0: float, C: float, mu: float, sig: float, T: int):
    """
    Approximate P5 / P95 by shifting the lognormal median by ±1.645 σ√T.
    The contribution annuity is treated as growing at the same geometric rate.
    """
    if sig == 0.0:
        v = det_terminal(W0, C, mu, T)
        return v, v
    g  = mu - sig ** 2 / 2.0
    sT = sig * np.sqrt(T)
    # Initial wealth
    w0_med = W0 * np.exp(T * g)
    w0_p5  = W0 * np.exp(T * g - 1.645 * sT)
    w0_p95 = W0 * np.exp(T * g + 1.645 * sT)
    # Contributions (continuous annuity median; spread proportionally)
    if abs(g) > 1e-10:
        c_med = C * 12.0 * (np.exp(T * g) - 1.0) / g
    else:
        c_med = C * 12.0 * T
    spread = 0.0 if w0_med < 1e-9 else (c_med / w0_med)
    return w0_p5 * (1 + spread), w0_p95 * (1 + spread)

# ── 4. Cases ──────────────────────────────────────────────────────────────────
SIMS = 1_000
T    = 20

CASES = [
    ("A", 100_000,     0, T, 0.0,  "Pure initial-wealth compounding (no contributions, σ=0)"),
    ("B",       0, 1_000, T, 0.0,  "Pure Bug #1 — contribution timing (σ=0, W0=0)"),
    ("C", 100_000,     0, T, SIG,  "Pure Bug #2 — stochastic drift, no contributions"),
    ("D",       0, 1_000, T, SIG,  "Stochastic + contributions (combined)"),
    ("E", 100_000, 1_000, T, SIG,  "Full real-world case"),
]

for label, W0, monthly, years, sigma, desc in CASES:
    df, w = make_df(MU, sigma)
    # Use the synthetic data's own annualized mean as the target so shift≈0.
    # This isolates Bug #1 (timing) in A/B; C/D/E verify stochastic correctness.
    mu_for_mc = np.array([df["SYN"].mean() * TRADING_DAYS])
    _, tw = mc_goal_prob_bootstrap(
        df, w, mu_for_mc,
        W0=W0, monthly=monthly, years=years,
        goal=1e18,   # never triggers — we only want terminal_wealth
        sims=SIMS, seed=0,
    )
    mc_p5, mc_p50, mc_p95 = np.percentile(tw, [5, 50, 95])

    det  = det_terminal(W0, monthly, MU, years)
    tp50 = theo_p50(W0, monthly, MU, sigma, years)
    tp5, tp95 = theo_p5_p95(W0, monthly, MU, sigma, years)
    ratio = mc_p50 / tp50 if tp50 > 1e-3 else float("nan")

    print(f"Case {label}: {desc}")
    print(f"  Deterministic theoretical:      ${det:>13,.0f}")
    print(f"  MC   P5  / P50  / P95:          "
          f"${mc_p5:>10,.0f} / ${mc_p50:>10,.0f} / ${mc_p95:>10,.0f}")
    print(f"  Theo P5  / P50  / P95:          "
          f"${tp5:>10,.0f} / ${tp50:>10,.0f} / ${tp95:>10,.0f}")
    print(f"  Ratio MC_P50 / theo_P50:        {ratio:.2f}×")
    print()
