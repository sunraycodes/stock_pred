"""
backtest.py  -  "Would this ranking have worked in the past?"

Walk-forward test:
  * On each rebalance date we rank the companies using ONLY data up to that
    day (no peeking at the future), buy the top N equally, and hold until the
    next rebalance.
  * We trade one day AFTER the signal (you can't trade at the close you just
    used to decide) and pay a cost on everything bought or sold.
  * We compare against three yardsticks:
      1. Nifty 50 buy-and-hold
      2. Equal-weight holding of ALL the same companies  (isolates the ranking's value)
      3. Hundreds of RANDOM top-N portfolios            (is the ranking better than luck?
         compared before costs, so it isolates stock-picking ability)
"""
import numpy as np
import pandas as pd

import risk_engine as risk

STRATEGY = "Top-ranked picks"
UNIVERSE = "Equal-weight (all companies)"
NIFTY = "Nifty 50"


def _hist_cvar_1d(simple_ret: pd.Series, confidence: float = 0.95) -> float:
    """Average daily loss on the worst 5% of days over the last year (a quick tail-risk proxy)."""
    r = simple_ret.dropna().iloc[-risk.TRADING_DAYS:]
    if len(r) < 60:
        return float("nan")
    q = r.quantile(1 - confidence)
    tail = r[r <= q]
    return float(max(-tail.mean(), 0.0))


def select_top(close_upto: pd.DataFrame, top_n: int):
    """
    Rank companies using ONLY the data passed in, and return (chosen tickers, scores).
    Same three factors as the app's ranking: 6-1 month momentum, 1-year Sharpe, low tail risk.
    """
    simple = close_upto.pct_change()
    cols = list(close_upto.columns)
    mom = pd.Series({t: risk.momentum(close_upto[t]) for t in cols})
    shp = pd.Series({t: risk.sharpe_ratio(simple[t]) for t in cols})
    tail = pd.Series({t: _hist_cvar_1d(simple[t]) for t in cols})
    score = risk.factor_score(mom, shp, tail)
    ranked = score.sort_values(ascending=False, kind="mergesort")  # stable on ties
    return list(ranked.index[:top_n]), score


def perf_stats(equity: pd.Series) -> dict:
    r = equity.pct_change().dropna()
    days = len(r)
    total = float(equity.iloc[-1] / equity.iloc[0] - 1)
    vol = float(r.std() * np.sqrt(risk.TRADING_DAYS))
    return {
        "Total return": total,
        "CAGR": float((1 + total) ** (risk.TRADING_DAYS / days) - 1),
        "Volatility": vol,
        "Sharpe": float((r.mean() * risk.TRADING_DAYS - risk.RISK_FREE) / vol) if vol > 0 else float("nan"),
        "Max drawdown": float((equity / equity.cummax() - 1).min()),
    }


def run_backtest(close: pd.DataFrame, bench: pd.Series, top_n: int = 5, rebalance_days: int = 21,
                 cost: float = 0.0015, lag: int = 1, warmup: int = 252,
                 n_random: int = 500, seed: int = 0) -> dict:
    """
    close  : daily adjusted closes, one column per company
    bench  : daily Nifty 50 closes
    cost   : fraction paid per unit bought or sold (0.0015 = 0.15%)
    """
    close = close.dropna()
    bench = bench.reindex(close.index).ffill()
    tickers = list(close.columns)
    n = len(close)
    if top_n >= len(tickers):
        raise ValueError("Choose fewer top picks than the number of companies.")

    sig = list(range(warmup, n - lag - 2, rebalance_days))  # signal days
    if len(sig) < 6:
        raise ValueError("Not enough price history for a meaningful backtest (need about 2+ years).")
    entries = [s + lag for s in sig]                         # trade days
    bounds = entries + [min(entries[-1] + rebalance_days, n - 1)]
    P = len(entries)

    cur_s = cur_u = 100.0
    pieces_s, pieces_u = [], []
    strat_ret, strat_gross, univ_ret, bench_ret, turnovers, holdings = [], [], [], [], [], []
    R = np.zeros((P, len(tickers)))
    prev_w = pd.Series(0.0, index=tickers)

    for k in range(P):
        s, b0, b1 = sig[k], bounds[k], bounds[k + 1]
        chosen, _ = select_top(close.iloc[: s + 1], top_n)   # data up to the signal day only

        w = pd.Series(0.0, index=tickers)
        w[chosen] = 1.0 / top_n
        turnover = float((w - prev_w).abs().sum())            # everything bought + sold
        prev_w = w
        turnovers.append(turnover)

        seg = close.iloc[b0: b1 + 1]
        rel = seg / seg.iloc[0]
        R[k] = (rel.iloc[-1] - 1).to_numpy()
        strat_gross.append(float(rel[chosen].mean(axis=1).iloc[-1] - 1))

        start = cur_s
        vals = start * (1 - cost * turnover) * rel[chosen].mean(axis=1).iloc[1:]
        cur_s = float(vals.iloc[-1])
        strat_ret.append(cur_s / start - 1)
        pieces_s.append(vals)

        start_u = cur_u
        vals_u = start_u * (1 - cost * (1.0 if k == 0 else 0.0)) * rel.mean(axis=1).iloc[1:]
        cur_u = float(vals_u.iloc[-1])
        univ_ret.append(cur_u / start_u - 1)
        pieces_u.append(vals_u)

        bench_ret.append(float(bench.iloc[b1] / bench.iloc[b0] - 1))
        holdings.append({"Rebalance date": close.index[s].date(), "Held": ", ".join(chosen)})

    d0 = close.index[bounds[0]]
    first = pd.Series([100.0], index=[d0])
    curves = pd.DataFrame({
        STRATEGY: pd.concat([first] + pieces_s),
        UNIVERSE: pd.concat([first] + pieces_u),
        NIFTY: 100 * bench.iloc[bounds[0]: bounds[-1] + 1] / bench.iloc[bounds[0]],
    })
    stats = pd.DataFrame({c: perf_stats(curves[c]) for c in curves}).T

    # ---- random top-N portfolios, same schedule and same costs ----
    rng = np.random.default_rng(seed)
    M = len(tickers)
    top_idx = np.argsort(-rng.random((n_random, P, M)), axis=2)[:, :, :top_n]
    W = np.zeros((n_random, P, M))
    np.put_along_axis(W, top_idx, 1.0 / top_n, axis=2)
    prevW = np.concatenate([np.zeros((n_random, 1, M)), W[:, :-1, :]], axis=1)
    turn = np.abs(W - prevW).sum(axis=2)
    gross = (W * R[None]).sum(axis=2)
    days = bounds[-1] - bounds[0]
    # Compare BEFORE costs: random portfolios churn the whole basket every month and would
    # pay far more in costs than a stable ranking, which would flatter the ranking unfairly.
    random_cagr = np.prod(1 + gross, axis=1) ** (risk.TRADING_DAYS / days) - 1
    strat_gross_cagr = float(np.prod(1 + np.array(strat_gross)) ** (risk.TRADING_DAYS / days) - 1)

    excess = np.array(strat_ret) - np.array(univ_ret)
    t_stat = float(excess.mean() / (excess.std(ddof=1) / np.sqrt(P))) if excess.std(ddof=1) > 0 else float("nan")

    return {
        "curves": curves,
        "stats": stats,
        "n_periods": P,
        "pct_beat_random": float((random_cagr < strat_gross_cagr).mean()),
        "strat_gross_cagr": strat_gross_cagr,
        "random_median": float(np.median(random_cagr)),
        "n_random": n_random,
        "t_stat": t_stat,
        "hit_vs_nifty": float((np.array(strat_ret) > np.array(bench_ret)).mean()),
        "hit_vs_universe": float((np.array(strat_ret) > np.array(univ_ret)).mean()),
        "avg_turnover": float(np.mean(turnovers)),
        "holdings": pd.DataFrame(holdings),
        "start": d0.date(),
        "end": close.index[bounds[-1]].date(),
    }