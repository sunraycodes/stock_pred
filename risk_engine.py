"""
risk_engine.py  -  all the maths of the app (no UI, no internet).

Keeping the maths separate from the UI means we can test it on its own and
later reuse it for the intraday mode.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE = 0.065  # assumed annual risk-free rate (approx. Indian govt bond yield)


# --------------------------------------------------------------------------
# 1. Basic risk measurements (what happened in the past)
# --------------------------------------------------------------------------
def annual_volatility(log_ret: pd.Series) -> float:
    """Std-dev of daily returns scaled to a year. Bigger = wilder price swings."""
    return float(log_ret.std() * np.sqrt(TRADING_DAYS))


def max_drawdown(close: pd.Series) -> float:
    """Worst peak-to-trough fall (negative number, e.g. -0.35 = -35%)."""
    return float((close / close.cummax() - 1).min())


def beta(stock_ret: pd.Series, market_ret: pd.Series) -> float:
    """How strongly the stock moves with the market (1.0 = same as Nifty)."""
    df = pd.concat([stock_ret, market_ret], axis=1, join="inner").dropna()
    if len(df) < 60:
        return float("nan")
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


def atr_percent(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> float:
    """Average True Range as a % of price = the stock's normal daily 'wiggle'."""
    df = pd.concat([high, low, close], axis=1, keys=["h", "l", "c"]).dropna()
    prev_close = df["c"].shift(1)
    true_range = pd.concat(
        [df["h"] - df["l"], (df["h"] - prev_close).abs(), (df["l"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window).mean().iloc[-1]
    return float(atr / df["c"].iloc[-1])


def historical_var_cvar(log_ret: pd.Series, horizon: int, confidence: float = 0.95):
    """
    Value at Risk and Expected Shortfall over `horizon` trading days, from
    real historical windows. Returned as positive loss fractions.
    VaR  = loss you'd only exceed in 5% of cases.
    CVaR = average loss in those worst 5% of cases.
    """
    r = log_ret.dropna()
    if len(r) >= horizon * 3:
        hr = np.expm1(r.rolling(horizon).sum().dropna())
    else:  # not enough history: fall back to square-root-of-time scaling
        hr = np.expm1(r * np.sqrt(horizon))
    q = hr.quantile(1 - confidence)
    tail = hr[hr <= q]
    return max(float(-q), 0.0), max(float(-tail.mean()), 0.0)


def momentum(close: pd.Series) -> float:
    """Return over ~6 months, skipping the most recent month (standard '6-1' momentum)."""
    if len(close) < 148:
        return float("nan")
    return float(close.iloc[-22] / close.iloc[-148] - 1)


def sharpe_ratio(simple_ret: pd.Series, rf: float = RISK_FREE) -> float:
    """Last-1-year return earned per unit of volatility, above the risk-free rate."""
    r = simple_ret.dropna().iloc[-TRADING_DAYS:]
    if len(r) < 120 or r.std() == 0:
        return float("nan")
    return float((r.mean() * TRADING_DAYS - rf) / (r.std() * np.sqrt(TRADING_DAYS)))


def risk_rating(vol: float) -> str:
    """Rule-of-thumb label from annual volatility."""
    if vol < 0.20:
        return "Low"
    if vol < 0.32:
        return "Medium"
    return "High"


# --------------------------------------------------------------------------
# 2. Monte Carlo: simulate thousands of possible futures
# --------------------------------------------------------------------------
def simulate_paths(log_rets: pd.DataFrame, horizon: int, n_sims: int = 4000,
                   annual_drift: float = 0.08, seed: int = 42) -> np.ndarray:
    """
    Bootstrap simulation.
    - Each simulated day is a REAL historical day picked at random.
    - The same random day is used for all stocks -> correlations are preserved
      (if two stocks usually fall together, they do in the simulation too).
    - We remove the stock's own past average return and substitute a
      conservative assumed drift, because past returns are a poor guide to
      future returns.
    Returns array (n_sims, horizon, n_stocks) of price ratios vs today (1.0 = no change).
    """
    rng = np.random.default_rng(seed)
    data = log_rets.to_numpy(dtype=np.float32)
    demeaned = data - data.mean(axis=0)
    n_days, n_stocks = demeaned.shape

    idx = rng.integers(0, n_days, size=(n_sims, horizon))
    sampled = demeaned[idx]  # (sims, horizon, stocks)

    daily_var = demeaned.var(axis=0)
    daily_drift = np.log1p(annual_drift) / TRADING_DAYS - 0.5 * daily_var
    sampled += daily_drift.astype(np.float32)

    return np.exp(np.cumsum(sampled, axis=1))


def apply_stop(ratios: np.ndarray, stop_pct: float):
    """
    Apply a stop-loss to simulated paths for one stock.
    If the price closes at/below entry*(1-stop_pct) on any day, we exit on that
    day at that day's price (so a gap below the stop costs MORE than the stop
    distance - realistic). Otherwise we hold to the end.
    Returns (final_returns, hit_mask).
    """
    n_sims, horizon = ratios.shape
    below = ratios <= (1 - stop_pct)
    hit = below.any(axis=1)
    exit_day = np.where(hit, below.argmax(axis=1), horizon - 1)
    final = ratios[np.arange(n_sims), exit_day] - 1
    return final.astype(np.float64), hit


def summarize(final: np.ndarray) -> dict:
    """Plain-language outcome summary from simulated final returns."""
    p5, p50, p95 = np.percentile(final, [5, 50, 95])
    worst = final[final <= p5]
    return {
        "mean": float(final.mean()),
        "bad": float(p5),        # 1-in-20 bad case
        "typical": float(p50),
        "good": float(p95),      # 1-in-20 good case
        "cvar": float(max(-worst.mean(), 0.0)),
    }


# --------------------------------------------------------------------------
# 3. Position sizing (the heart of "tell me how much I can safely invest")
# --------------------------------------------------------------------------
def tail_loss(final: np.ndarray, target: float) -> float:
    """
    Loss (positive fraction) that is exceeded in only `target` of simulated
    outcomes, AFTER the stop-loss. This includes gaps past the stop, so it is
    always at least as big as the stop distance when stops are hit often.
    """
    return max(float(-np.quantile(final, target)), 0.0)


def position_size(price: float, stop_pct: float, max_loss: float,
                  capital: float, max_weight: float, tail_loss_pct: float = 0.0):
    """
    Size so that the 'bad case' loss equals your limit:
        invest = max_loss / max(stop distance, simulated bad-case loss)
    The simulated bad-case loss is >= the stop distance because prices can gap
    through a stop. Capped so no single stock takes more than `max_weight`.
    """
    invest = min(max_loss / max(stop_pct, tail_loss_pct), capital * max_weight)
    shares = int(invest // price)
    return shares, shares * price


def portfolio_allocation(prices: dict, stop_pcts: dict, finals: dict, max_loss: float,
                         capital: float, max_weight: float, target: float):
    """
    1) Split the loss budget equally across stocks ("risk budgeting").
    2) Scale down if that needs more than the available capital.
    3) Scale ALL positions by one common factor so that, over the simulated
       futures, the chance of the whole portfolio losing more than `max_loss`
       is about `target` (this accounts for stocks falling together and for gaps).
    Returns ({ticker: (shares, invested_amount)}, scale_factor_from_step_3, info_dict).
    """
    n = len(prices)
    budget = max_loss / n
    wanted = {t: min(budget / stop_pcts[t], capital * max_weight) for t in prices}
    total = sum(wanted.values())
    to_capital = capital / total if total > capital else 1.0
    base = {t: amt * to_capital for t, amt in wanted.items()}

    pnl = sum(base[t] * finals[t] for t in base)  # same simulated days -> correlation kept
    loss_q = float(-np.quantile(pnl, target))
    scale = min(1.0, max_loss / loss_q) if loss_q > 0 else 1.0

    out = {}
    for t, amt in base.items():
        shares = int((amt * scale) // prices[t])  # round DOWN: never exceed the plan
        out[t] = (shares, shares * prices[t])
    info = {"first_split": total, "after_capital": sum(base.values()), "loss_q": max(loss_q, 0.0)}
    return out, scale, info


# --------------------------------------------------------------------------
# 4. Ranking
# --------------------------------------------------------------------------
def factor_score(mom: pd.Series, sharpe: pd.Series, cvar: pd.Series) -> pd.Series:
    """
    0-100 score = average of three percentile ranks among the chosen companies:
      momentum (higher better), Sharpe (higher better), tail risk (lower better).
    """
    ranks = pd.concat(
        [mom.rank(pct=True), sharpe.rank(pct=True), (-cvar).rank(pct=True)], axis=1
    )
    return ranks.mean(axis=1, skipna=True) * 100