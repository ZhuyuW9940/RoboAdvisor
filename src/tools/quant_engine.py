import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252 # 设定一年中的交易日数量
DAYS_PER_MONTH = 21  # 252 / 12
RF_ANNUAL = 0.04     # Risk-free rate for CAL cash sleeve (annualized, nominal)

# -----------------------------
# 1) Data -> returns matrix
# -----------------------------
def build_returns_matrix(path: str, min_coverage: float = 0.8) -> pd.DataFrame:
    """
    Load WRDS/CRSP-style CSV or parquet and return a clean returns matrix:
      index = date, columns = tickers, values = daily returns.

    min_coverage: keep a date if at least this fraction of tickers have returns.
    """
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])

    # If present, make prices positive (CRSP sometimes stores PRC as negative)
    if "PRC" in df.columns:
        df["PRC"] = df["PRC"].abs()

    # Pivot to returns matrix
    returns = df.pivot(index="date", columns="TICKER", values="RET")

    # Keep rows with sufficient coverage; fill remaining gaps with 0 for simplicity
    min_non_na = max(1, int(min_coverage * returns.shape[1]))
    returns = returns.dropna(thresh=min_non_na).fillna(0.0)

    return returns

# -----------------------------
# Helpers: portfolio stats + optimizer
# -----------------------------
def portfolio_stats(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf_annual: float = 0.02):
    """Return (expected_return, volatility, sharpe) using annualized inputs."""
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = (ret - rf_annual) / vol if vol > 0 else np.nan
    return ret, vol, sharpe

def constrained_mv_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 3.0,
    cap: float = 0.20,
    ridge: float = 1e-6,
) -> np.ndarray:
    """
    Constrained mean-variance optimization:
      maximize  w'μ - (λ/2) w'Σw
      subject to  sum(w) = 1,  0 <= w_i <= cap

    Uses scipy SLSQP. risk_aversion (λ) is in the objective and NOT cancelled
    by normalization — higher λ genuinely shifts weight toward lower-variance assets.
    """
    n = len(mu)
    cov_reg = cov + ridge * np.eye(n)

    def objective(w):
        return -(w @ mu) + (risk_aversion / 2.0) * (w @ cov_reg @ w)

    def grad(w):
        return -mu + risk_aversion * (cov_reg @ w)

    result = minimize(
        objective,
        x0=np.ones(n) / n,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-9, "maxiter": 1000},
    )
    if result.success:
        w = np.clip(result.x, 0.0, cap)
        return w / w.sum()
    # Fallback: equal weight (should be rare)
    return np.ones(n) / n

# -----------------------------
# 2) returns -> optimized portfolio
# -----------------------------
def optimize_portfolio(
    returns: pd.DataFrame,
    risk_aversion: float = 3.0,
    cap: float = 0.20,
    mu_cap_low: float = -0.05,
    mu_cap_high: float = 0.15,
    ridge: float = 1e-6,
    rf_annual: float = 0.02,
):
    """
    Build annualized mu/cov, regularize expected returns, compute constrained portfolio weights.
    Returns:
      weights_series (pd.Series),
      stats_dict (ret/vol/sharpe),
      moments_dict (mu_annual_adj/cov_annual)
    """
    mu_daily = returns.mean()
    cov_daily = returns.cov()

    mu_annual = mu_daily * TRADING_DAYS
    cov_annual = cov_daily * TRADING_DAYS

    # Regularize mean (clip extreme sample means; upper raised to 0.25 to preserve signal)
    mu_annual_adj = mu_annual.clip(lower=mu_cap_low, upper=mu_cap_high)

    # Constrained mean-variance: max(w'μ - (λ/2)w'Σw), sum=1, 0<=w<=cap
    w = constrained_mv_weights(mu_annual_adj.values, cov_annual.values, risk_aversion, cap, ridge)

    ret, vol, sharpe = portfolio_stats(w, mu_annual_adj.values, cov_annual.values, rf_annual=rf_annual)

    weights = pd.Series(w, index=returns.columns).sort_values(ascending=False)
    stats = {"ret": ret, "vol": vol, "sharpe": sharpe}
    moments = {"mu_annual_adj": mu_annual_adj, "cov_annual": cov_annual}
    return weights, stats, moments


def optimize_max_sharpe(
    returns: pd.DataFrame,
    cap: float = 0.20,
    mu_cap_low: float = -0.05,
    mu_cap_high: float = 0.15,
    ridge: float = 1e-6,
    rf_annual: float = RF_ANNUAL,
):
    """
    Find the tangency portfolio (max-Sharpe) on the efficient frontier.
    Same μ/Σ regularization as optimize_portfolio. Same return signature
    (weights_series, stats_dict, moments_dict) for drop-in compatibility.
    Minimizes -Sharpe(w) = -(w'μ - rf) / sqrt(w'Σw) via SLSQP.
    """
    mu_daily = returns.mean()
    cov_daily = returns.cov()

    mu_annual = mu_daily * TRADING_DAYS
    cov_annual = cov_daily * TRADING_DAYS

    mu_annual_adj = mu_annual.clip(lower=mu_cap_low, upper=mu_cap_high)

    n = len(mu_annual_adj)
    mu_vals = mu_annual_adj.values
    cov_reg = cov_annual.values + ridge * np.eye(n)

    def neg_sharpe(w):
        ret = w @ mu_vals
        var = w @ cov_reg @ w
        vol = np.sqrt(var) if var > 0 else 1e-12
        return -(ret - rf_annual) / vol

    def grad_neg_sharpe(w):
        ret = w @ mu_vals
        var = w @ cov_reg @ w
        vol = np.sqrt(var) if var > 1e-24 else 1e-12
        excess = ret - rf_annual
        d_vol = (cov_reg @ w) / vol
        return -(vol * mu_vals - excess * d_vol) / var

    result = minimize(
        neg_sharpe,
        x0=np.ones(n) / n,
        jac=grad_neg_sharpe,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-9, "maxiter": 1000},
    )
    if result.success:
        w = np.clip(result.x, 0.0, cap)
        w = w / w.sum()
    else:
        w = np.ones(n) / n

    ret, vol, sharpe = portfolio_stats(w, mu_vals, cov_annual.values, rf_annual=rf_annual)
    weights = pd.Series(w, index=returns.columns).sort_values(ascending=False)
    stats = {"ret": ret, "vol": vol, "sharpe": sharpe}
    moments = {"mu_annual_adj": mu_annual_adj, "cov_annual": cov_annual}
    return weights, stats, moments


# -----------------------------
# 3) Goal simulation (bootstrap)
# -----------------------------
def mc_goal_prob_bootstrap(
    returns: pd.DataFrame,
    weights: np.ndarray,
    mu_annual_adj: np.ndarray,
    W0: float = 50000,
    monthly: float = 800,
    years: int = 25,
    goal: float = 1500000,
    sims: int = 5000,
    seed: int = 0,
    cash_weight: float = 0.0,
):
    """
    Bootstrap daily portfolio returns to simulate monthly wealth.
    Monthly stepping (21 trading days/month), contribution added end-of-month.
    Daily return series is mean-adjusted so annualized drift matches mu_annual_adj @ weights.
    cash_weight: fraction held in cash earning RF_ANNUAL; the rest in the risky portfolio.
    Mean adjustment targets the risky portfolio's drift only; blending happens at sim time.
    """
    rng = np.random.default_rng(seed)

    port_daily = returns.values @ weights
    port_daily = port_daily[~np.isnan(port_daily)]
    if len(port_daily) == 0:
        return 0.0, np.full(sims, W0, dtype=float), 0.0

    port_daily_actual_mean_annual = port_daily.mean() * TRADING_DAYS
    target_annual_mean = float(mu_annual_adj @ weights)
    daily_shift = (target_annual_mean - port_daily_actual_mean_annual) / TRADING_DAYS
    port_daily_adj = port_daily + daily_shift

    cash_monthly_ret = (1.0 + RF_ANNUAL) ** (1.0 / 12) - 1.0
    risky_weight = 1.0 - cash_weight

    months = years * 12
    W_history = np.empty((sims, months + 1), dtype=float)
    W_history[:, 0] = W0
    W = np.full(sims, W0, dtype=float)
    for t in range(months):
        idx = rng.integers(0, len(port_daily_adj), size=(sims, DAYS_PER_MONTH))
        risky_monthly_ret = (1.0 + port_daily_adj[idx]).prod(axis=1) - 1.0
        blended_ret = risky_weight * risky_monthly_ret + cash_weight * cash_monthly_ret
        W = W * (1.0 + blended_ret) + monthly
        W_history[:, t + 1] = W

    prob = float((W >= goal).mean())

    # P5 of ALL rolling 12-month windows — "typical bad year" (1-in-20 random year),
    # NOT per-path minimum (which would be worst-year-in-25-years, far more extreme).
    W_start_arr = W_history[:, :months - 11]   # cols 0 .. months-12
    W_end_arr   = W_history[:, 12:]             # cols 12 .. months
    rolling_ret = (W_end_arr - monthly * 12) / W_start_arr - 1.0
    worst_12m_p5 = float(np.percentile(rolling_ret, 5))

    return prob, W, worst_12m_p5


# -----------------------------
# 4) Portfolio -> scenarios + goal simulation
# -----------------------------
def run_goal_and_scenarios(
    returns: pd.DataFrame,
    weights: pd.Series,
    mu_annual_adj: np.ndarray,
    goal_amount: float = 1500000,
    horizon_years: int = 25,
    initial_wealth: float = 50000,
    monthly_contribution: float = 800,
    sims: int = 5000,
    seed: int = 0,
    shock: float = -0.20,
    cash_weight: float = 0.0,
):
    """
    Runs:
      - baseline bootstrap goal probability + terminal wealth distribution
      - scenarios:
          * market_drop_20pct: shock applied to initial wealth (simple proxy)
          * delay_5_years: horizon_years + 5
          * monthly_minus_200 / monthly_plus_200
    Returns dict ready for the Summary Agent.
    """
    w = weights.values

    # Baseline
    prob, terminal_wealth, worst_12m_drawdown = mc_goal_prob_bootstrap(
        returns,
        w,
        mu_annual_adj,
        W0=initial_wealth,
        monthly=monthly_contribution,
        years=horizon_years,
        goal=goal_amount,
        sims=sims,
        seed=seed,
        cash_weight=cash_weight,
    )

    p5, p50, p95 = np.percentile(terminal_wealth, [5, 50, 95]).tolist()

    # Scenario: delay retirement by 5 years (save/invest 5 more years)
    prob_delay, _, _ = mc_goal_prob_bootstrap(
        returns,
        w,
        mu_annual_adj,
        W0=initial_wealth,
        monthly=monthly_contribution,
        years=horizon_years + 5,
        goal=goal_amount,
        sims=sims,
        seed=seed + 1,
        cash_weight=cash_weight,
    )

    # Scenario: contribution down/up
    prob_down, _, _ = mc_goal_prob_bootstrap(
        returns,
        w,
        mu_annual_adj,
        W0=initial_wealth,
        monthly=max(monthly_contribution - 200, 0),
        years=horizon_years,
        goal=goal_amount,
        sims=sims,
        seed=seed + 2,
        cash_weight=cash_weight,
    )

    prob_up, _, _ = mc_goal_prob_bootstrap(
        returns,
        w,
        mu_annual_adj,
        W0=initial_wealth,
        monthly=monthly_contribution + 200,
        years=horizon_years,
        goal=goal_amount,
        sims=sims,
        seed=seed + 3,
        cash_weight=cash_weight,
    )

    # Scenario: market drop (simple proxy: shock initial wealth)
    prob_shock, _, _ = mc_goal_prob_bootstrap(
        returns,
        w,
        mu_annual_adj,
        W0=initial_wealth * (1.0 + shock),
        monthly=monthly_contribution,
        years=horizon_years,
        goal=goal_amount,
        sims=sims,
        seed=seed + 4,
        cash_weight=cash_weight,
    )

    return {
        "goal_probability":            prob,
        "terminal_wealth":             terminal_wealth,
        "terminal_wealth_percentiles": {"p5": p5, "p50": p50, "p95": p95},
        "worst_12m_drawdown":          worst_12m_drawdown,
        "scenario_probabilities": {
            "market_drop_20pct": prob_shock,
            "delay_5_years": prob_delay,
            "monthly_minus_200": prob_down,
            "monthly_plus_200": prob_up,
        },
    }

# -----------------------------
# 5) CAL — three cash-weight mixes of one tangency portfolio
# -----------------------------
def compute_frontier_portfolios(
    returns: pd.DataFrame,
    portfolio_configs: list[dict],
    goal_amount: float = 1_500_000,
    horizon_years: int = 25,
    initial_wealth: float = 50_000,
    monthly_contribution: float = 800,
    sims: int = 1000,
) -> list[dict]:
    """
    Capital Allocation Line construction: one max-Sharpe tangency portfolio,
    three client-facing options differing only in cash_weight.

    Each entry in portfolio_configs must have:
        label (str)        – human-readable name
        cash_weight (float) – fraction held in cash earning RF_ANNUAL

    Returns a list of result dicts (one per config), each containing:
        label, cash_weight, weights (pd.Series), stats (dict),
        goal_probability (float), terminal_wealth_percentiles (dict),
        scenario_probabilities (dict)
    """
    # One tangency portfolio for all three options
    weights, tangency_stats, moments = optimize_max_sharpe(returns)
    mu_annual_adj = moments["mu_annual_adj"].values

    results = []
    for i, config in enumerate(portfolio_configs):
        cash_w = config["cash_weight"]

        # Blended stats via CAL formula (Sharpe is invariant on the CAL)
        blended_ret = (1.0 - cash_w) * tangency_stats["ret"] + cash_w * RF_ANNUAL
        blended_vol = (1.0 - cash_w) * tangency_stats["vol"]
        blended_sharpe = tangency_stats["sharpe"]

        goal_sim = run_goal_and_scenarios(
            returns,
            weights,
            mu_annual_adj,
            goal_amount=goal_amount,
            horizon_years=horizon_years,
            initial_wealth=initial_wealth,
            monthly_contribution=monthly_contribution,
            sims=sims,
            seed=i * 10,
            cash_weight=cash_w,
        )
        results.append({
            "label":                       config["label"],
            "cash_weight":                 cash_w,
            "weights":                     weights,
            "stats":                       {"ret": blended_ret, "vol": blended_vol, "sharpe": blended_sharpe},
            "goal_probability":            goal_sim["goal_probability"],
            "terminal_wealth_percentiles": goal_sim["terminal_wealth_percentiles"],
            "scenario_probabilities":      goal_sim["scenario_probabilities"],
            "worst_12m_drawdown":          goal_sim["worst_12m_drawdown"],
        })
    return results


# -----------------------------
# Smoke test (optional)
# -----------------------------
if __name__ == "__main__":
    r = build_returns_matrix("data/sp100_daily.csv")
    w, stats, moments = optimize_portfolio(r)
    out = run_goal_and_scenarios(r, w, moments["mu_annual_adj"].values)
    print(stats)
    print(out["goal_probability"])