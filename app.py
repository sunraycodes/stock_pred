"""
app.py  -  the Streamlit user interface.
Run with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import risk_engine as risk
from data import COMPANIES, MARKET_TICKER, load_fundamentals, load_market_data

st.set_page_config(page_title="Risk-First Investing Assistant", page_icon="📉", layout="wide")

HORIZONS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}
N_SIMS = 4000
MAX_COMPANIES = 10


# ---------- small formatting helpers ----------
def inr(x: float) -> str:
    """Rupee amount with Indian digit grouping (12,34,567)."""
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if x < 0 else "") + "₹" + s


def pct(x: float, d: int = 1) -> str:
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}%"


# ---------- header ----------
st.title("📉 Risk-First Investing Assistant")
st.warning(
    "Educational tool, not financial advice. Forecasts are estimates from past price behaviour "
    "and can be badly wrong. Practise with paper trades before using real money."
)

# ---------- sidebar: user inputs ----------
with st.sidebar:
    st.header("1. Your limits")
    capital = st.number_input("Total capital (₹)", min_value=10_000, value=100_000, step=10_000)
    max_loss = st.number_input("Maximum loss you can afford (₹)", min_value=500, value=5_000, step=500)
    horizon_label = st.select_slider("Holding period", options=list(HORIZONS), value="3 months")
    horizon_days = HORIZONS[horizon_label]

    st.header("2. Companies")
    chosen = st.multiselect(
        "Pick companies to analyse", options=list(COMPANIES),
        default=["Reliance Industries", "TCS", "Infosys", "HDFC Bank"],
        max_selections=MAX_COMPANIES,
    )
    extra = st.text_input("Add other NSE tickers (comma-separated)", placeholder="e.g. DMART, ZOMATO")

    with st.expander("Advanced settings"):
        atr_mult = st.slider("Stop-loss width (× normal daily range)", 1.0, 4.0, 2.0, 0.5,
                             help="Wider stops get hit less by normal noise but mean a smaller position.")
        annual_drift = st.slider("Assumed yearly return (%)", 0, 20, 8) / 100
        max_weight = st.slider("Max share of capital in one stock (%)", 10, 100, 40, 5) / 100
        target_breach = st.select_slider(
            "Acceptable chance of losing more than my limit", options=[1, 2, 5, 10], value=5,
            format_func=lambda v: f"{v}%",
            help="Positions are sized so the simulated chance of exceeding your loss limit stays near this.",
        ) / 100

    st.caption(
        f"That is {max_loss / capital:.1%} of your capital. Each stock is also capped at "
        f"{max_weight:.0%} of capital (₹{capital * max_weight:,.0f})."
    )

if max_loss >= capital:
    st.error("Your maximum loss must be smaller than your capital.")
    st.stop()

st.caption(
    f"Currently using: capital {inr(capital)} · max loss {inr(max_loss)} · holding period "
    f"{horizon_label} ({horizon_days} trading days) · acceptable chance of exceeding limit "
    f"{target_breach:.0%} · per-stock cap {max_weight:.0%} · stop width {atr_mult}× daily range"
)

ticker_name = {COMPANIES[n]: n for n in chosen}
for t in [x.strip().upper() for x in extra.split(",") if x.strip()]:
    if not t.endswith((".NS", ".BO")):
        t += ".NS"
    ticker_name.setdefault(t, t.replace(".NS", "").replace(".BO", ""))
if not ticker_name:
    st.info("Pick at least one company in the sidebar.")
    st.stop()
if len(ticker_name) > MAX_COMPANIES:
    st.error(f"Please analyse at most {MAX_COMPANIES} companies at a time.")
    st.stop()

# ---------- data ----------
try:
    close, high, low, failed = load_market_data(tuple(ticker_name))
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()
if failed:
    st.warning("No data found for: " + ", ".join(failed) + ". Check the ticker symbols.")

tickers = [t for t in ticker_name if t in close.columns]
if not tickers:
    st.error("None of the selected companies returned data.")
    st.stop()

stock_close = close[tickers]
log_rets = np.log(stock_close / stock_close.shift(1))
joint = log_rets.dropna()  # only days where every selected stock traded
if len(joint) < 250:
    st.error("Not enough shared price history across these companies (need about 1 year).")
    st.stop()
mkt_ret = (np.expm1(np.log(close[MARKET_TICKER] / close[MARKET_TICKER].shift(1)))
           if MARKET_TICKER in close.columns else None)

# ---------- simulate: one set of futures to SIZE positions, a separate set to CHECK them ----------
ratios_cal = risk.simulate_paths(joint, horizon_days, N_SIMS, annual_drift, seed=42)
ratios_val = risk.simulate_paths(joint, horizon_days, N_SIMS, annual_drift, seed=2026)
col_idx = {t: i for i, t in enumerate(joint.columns)}

rows, finals_cal, finals_val, stops, prices = [], {}, {}, {}, {}
for t in tickers:
    c = stock_close[t].dropna()
    r = log_rets[t].dropna()
    price = float(c.iloc[-1])
    vol = risk.annual_volatility(r)
    atrp = risk.atr_percent(high[t], low[t], stock_close[t])
    stop_pct = float(np.clip(atr_mult * atrp, 0.03, 0.25))

    # size from the simulated bad case (includes gaps past the stop)
    final_cal, _ = risk.apply_stop(ratios_cal[:, :, col_idx[t]], stop_pct)
    loss_q = risk.tail_loss(final_cal, target_breach)
    shares, invest = risk.position_size(price, stop_pct, max_loss, capital, max_weight, loss_q)
    by_risk = max_loss / max(stop_pct, loss_q)

    # report results from the independent simulations
    final, hit = risk.apply_stop(ratios_val[:, :, col_idx[t]], stop_pct)
    s = risk.summarize(final)
    var_h, cvar_h = risk.historical_var_cvar(r, horizon_days)

    finals_cal[t], finals_val[t], stops[t], prices[t] = final_cal, final, stop_pct, price
    rows.append({
        "Ticker": t, "Company": ticker_name[t], "Price": price, "Volatility": vol,
        "Max drawdown": risk.max_drawdown(c),
        "Beta": risk.beta(np.expm1(r), mkt_ret) if mkt_ret is not None else np.nan,
        "Risk": risk.risk_rating(vol), "Stop %": stop_pct, "Shares": shares, "Invest": invest,
        "Size set by": ("Your loss limit" if by_risk <= capital * max_weight
                        else f"{max_weight:.0%} cap per stock"),
        "By stop": max_loss / stop_pct, "By risk": by_risk, "Cap amt": capital * max_weight,
        "P(stop hit)": float(hit.mean()),
        "P(loss>limit)": float((invest * final <= -max_loss).mean()),
        "Bad": invest * s["bad"], "Typical": invest * s["typical"], "Good": invest * s["good"],
        "Bad %": s["bad"], "Typical %": s["typical"], "Good %": s["good"],
        "Momentum": risk.momentum(c),
        "Sharpe": risk.sharpe_ratio(np.expm1(r)),
        "CVaR": s["cvar"], "Hist VaR": var_h,
    })

table = pd.DataFrame(rows).set_index("Ticker")
table["Score"] = risk.factor_score(table["Momentum"], table["Sharpe"], table["CVaR"])
table = table.sort_values("Score", ascending=False)

cap_limited = table["Size set by"] != "Your loss limit"
if cap_limited.any():
    limited_companies = ", ".join(ticker_name[t] for t in table.index[cap_limited])
    st.info(
        f"The {max_weight:.0%} per-stock capital cap is limiting investment for: {limited_companies}. "
        "For those stocks, increasing your maximum loss will not increase the amount to invest until "
        "the loss limit becomes the tighter constraint. Raise the cap under Advanced settings if "
        "you want to allow larger positions."
    )

tab_rank, tab_detail, tab_port, tab_bt, tab_how = st.tabs(
    ["🏆 Ranking", "🔍 Company detail", "🧺 Portfolio", "📈 Backtest", "📘 How it works"]
)

# ---------- tab 1: ranking ----------
with tab_rank:
    st.subheader(f"Best fits for a {inr(max_loss)} loss limit over {horizon_label}")
    st.caption("Each row assumes you put your whole loss budget into that single stock. "
               "See the Portfolio tab for splitting across several.")
    show = pd.DataFrame({
        "Company": table["Company"],
        "Score (0-100)": table["Score"].round(0),
        "Risk": table["Risk"],
        "Price": table["Price"].map(lambda v: f"₹{v:,.2f}"),
        "Stop-loss": table["Stop %"].map(lambda v: f"-{v:.1%}"),
        "Max to invest": table["Invest"].map(inr),
        "Size set by": table["Size set by"],
        "Shares": table["Shares"],
        "Bad case (1 in 20)": table["Bad"].map(inr),
        "Typical": table["Typical"].map(inr),
        "Good case (1 in 20)": table["Good"].map(inr),
        "Chance stop is hit": table["P(stop hit)"].map(lambda v: pct(v, 0)),
        "Chance loss > limit": table["P(loss>limit)"].map(lambda v: pct(v, 1)),
    })
    st.dataframe(show, width="stretch")
    with st.expander("Why these amounts? (which limit decides)"):
        why = pd.DataFrame({
            "Company": table["Company"],
            "Stop-loss only": table["By stop"].map(inr),
            "With bad-case buffer": table["By risk"].map(inr),
            f"{max_weight:.0%} cap per stock": table["Cap amt"].map(inr),
            "Amount used": table["Invest"].map(inr),
            "Decided by": table["Size set by"],
        })
        st.dataframe(why, width="stretch", hide_index=True)
        st.caption("The amount used is the smallest of the three columns. If the cap is the smallest, "
                   "changing your max loss or the breach-chance slider cannot change it.")
    st.caption("Score = average rank on 6-month momentum, 1-year risk-adjusted return (Sharpe) and low "
               "tail risk. It is a screening aid, not a prediction. Bad/Good cases are the 5th and 95th "
               "percentile of 4,000 simulated outcomes, after the stop-loss.")

# ---------- tab 2: detail ----------
with tab_detail:
    pick = st.selectbox("Company", options=list(table.index), format_func=lambda t: ticker_name[t])
    row = table.loc[pick]
    stop_price = row["Price"] * (1 - row["Stop %"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max to invest", inr(row["Invest"]), f"{int(row['Shares'])} shares", delta_color="off")
    c2.metric("Stop-loss price", f"₹{stop_price:,.2f}", f"-{row['Stop %']:.1%}", delta_color="off")
    c3.metric("Chance stop is hit", pct(row["P(stop hit)"], 0))
    c4.metric("Risk rating", row["Risk"], f"{row['Volatility']:.0%} yearly volatility", delta_color="off")

    left, right = st.columns(2)
    with left:
        hist = stock_close[pick].dropna().iloc[-252:]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Price"))
        fig.add_hline(y=stop_price, line_dash="dash", line_color="red", annotation_text="Stop-loss")
        fig.update_layout(title="Last 12 months", height=350, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig2 = px.histogram(x=finals_val[pick] * 100, nbins=50,
                            labels={"x": f"Return after {horizon_label} (%)"},
                            title=f"4,000 simulated outcomes ({horizon_label})")
        fig2.add_vline(x=-row["Stop %"] * 100, line_dash="dash", line_color="red")
        fig2.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig2, width="stretch")

    st.markdown("**Why this rating**")
    reasons = [
        f"Annual volatility is {row['Volatility']:.0%} ({row['Risk'].lower()} risk): in a normal year "
        f"the price swings roughly ±{row['Volatility']:.0%}.",
        f"Its worst fall from a peak in the last 5 years was {row['Max drawdown']:.0%}.",
    ]
    if pd.notna(row["Momentum"]):
        reasons.append(f"Price {'rose' if row['Momentum'] > 0 else 'fell'} {abs(row['Momentum']):.0%} "
                       "over the ~6 months before the latest month.")
    if pd.notna(row["Beta"]):
        how = ("more than" if row["Beta"] > 1.2 else "less than" if row["Beta"] < 0.8 else "about as much as")
        reasons.append(f"Beta {row['Beta']:.2f}: it tends to move {how} the Nifty 50.")
    reasons.append(f"Historically, in the worst 5% of {horizon_label} periods it lost at least "
                   f"{row['Hist VaR']:.0%} (average {row['CVaR']:.0%} in that tail, after the stop).")
    for line in reasons:
        st.write("• " + line)

    f = load_fundamentals(pick)
    if f:
        st.markdown("**Company basics**")
        st.dataframe(pd.DataFrame({"Value": {k: ("n/a" if v is None else v) for k, v in f.items()}}).astype(str),
                     width="stretch")

# ---------- tab 3: portfolio ----------
with tab_port:
    st.subheader("Splitting your loss budget across all selected companies")
    alloc, scale, pinfo = risk.portfolio_allocation(prices, stops, finals_cal, max_loss, capital,
                                                    max_weight, target_breach)
    # checked on separate simulations; same days across stocks -> correlation kept
    pnl = sum(alloc[t][1] * finals_val[t] for t in tickers)
    invested = sum(a[1] for a in alloc.values())
    if scale < 0.999:
        st.info(f"Positions were reduced to {scale:.0%} of the first split so that the chance of losing "
                f"more than {inr(max_loss)} stays near {target_breach:.0%}. Stocks that fall together and "
                "gaps past a stop-loss make the plain stop-loss maths too optimistic.")

    with st.expander("Why this total? (step by step)", expanded=True):
        st.write(f"1. Splitting your {inr(max_loss)} loss budget equally gives a first split of "
                 f"{inr(pinfo['first_split'])} (each stock limited to {max_weight:.0%} of capital).")
        st.write(f"2. Fitting that into your capital of {inr(capital)} gives {inr(pinfo['after_capital'])}.")
        if scale >= 0.999:
            st.write(f"3. In the simulations this portfolio loses more than {inr(pinfo['loss_q'])} in "
                     f"{target_breach:.0%} of cases. That is already within your limit, so no further "
                     "reduction was needed. (Changing the max loss or the breach-chance slider only has an "
                     "effect once this step needs to shrink the positions.)")
        else:
            st.write(f"3. In the simulations this portfolio would lose more than {inr(pinfo['loss_q'])} in "
                     f"{target_breach:.0%} of cases, above your limit, so every position was scaled to "
                     f"{scale:.0%}.")
        st.write(f"**Final total invested: {inr(invested)}**")

    p5, p50, p95 = np.percentile(pnl, [5, 50, 95])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total invested", inr(invested), f"{invested / capital:.0%} of capital", delta_color="off")
    m2.metric("Chance loss > your limit", pct(float((pnl <= -max_loss).mean()), 1))
    m3.metric("Bad case (1 in 20)", inr(p5))
    m4.metric("Typical / Good (1 in 20)", f"{inr(p50)} / {inr(p95)}")

    alloc_df = pd.DataFrame({
        "Company": [ticker_name[t] for t in tickers],
        "Shares": [alloc[t][0] for t in tickers],
        "Amount": [inr(alloc[t][1]) for t in tickers],
        "Stop-loss price": [f"₹{prices[t] * (1 - stops[t]):,.2f}" for t in tickers],
        "Loss if stop hit": [inr(-alloc[t][1] * stops[t]) for t in tickers],
    })
    st.dataframe(alloc_df, width="stretch", hide_index=True)

    if len(tickers) > 1:
        corr = joint.corr()
        corr.index = corr.columns = [ticker_name[t] for t in corr.columns]
        avg_corr = corr.values[np.triu_indices(len(corr), 1)].mean()
        if avg_corr > 0.6:
            st.warning(f"These stocks are highly correlated (average {avg_corr:.2f}). They tend to fall "
                       "together, so diversification is weaker than it looks.")
        figc = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                         title="How closely the stocks move together (daily returns)")
        st.plotly_chart(figc, width="stretch")
    st.caption("Each stock gets an equal share of your loss budget. If every stop-loss were hit, the total "
               "loss would be about your limit. Stops trigger on daily closes here, so a sudden gap can "
               "make the real loss larger, which is why the chance of exceeding the limit is not zero.")

# ---------- tab: backtest ----------
with tab_bt:
    st.subheader("Would this ranking have worked in the past?")
    st.caption("On each rebalance date the ranking uses only the data available on that day, buys the top picks "
               "one day later, and holds until the next rebalance. Costs are included.")

    c1, c2, c3, c4 = st.columns(4)
    uni_choice = c1.radio("Companies to test", ["Starter list (14)", "My selected companies"])
    uni_tickers = list(COMPANIES.values()) if uni_choice.startswith("Starter") else list(tickers)
    max_top = max(2, min(8, len(uni_tickers) - 1))
    top_n = c2.slider("How many top picks to hold", 2, max_top, min(5, max_top))
    reb_label = c3.selectbox("Rebalance", ["Monthly", "Quarterly"])
    cost_pct = c4.slider("Cost per buy or sell (%)", 0.0, 0.5, 0.15, 0.05,
                         help="Brokerage, taxes and charges, per side. Delivery trades in India are roughly 0.1-0.2%.")

    if len(uni_tickers) < 4:
        st.info("Pick at least 4 companies in the sidebar (or use the starter list) to test a ranking.")
    elif st.button("Run backtest", type="primary"):
        with st.spinner("Downloading data and running the backtest..."):
            try:
                bt_close, _, _, _ = load_market_data(tuple(uni_tickers))
                cols = [t for t in uni_tickers if t in bt_close.columns]
                if MARKET_TICKER not in bt_close.columns:
                    raise ValueError("Could not load Nifty 50 data for the comparison.")
                res = bt.run_backtest(bt_close[cols], bt_close[MARKET_TICKER], top_n=top_n,
                                      rebalance_days=21 if reb_label == "Monthly" else 63,
                                      cost=cost_pct / 100)
                st.session_state["bt"] = {"res": res, "n_cos": len(cols), "top_n": top_n}
            except Exception as e:
                st.session_state.pop("bt", None)
                st.error(f"Backtest could not run: {e}")

    saved = st.session_state.get("bt")
    if saved:
        res, n_cos, top_n_used = saved["res"], saved["n_cos"], saved["top_n"]
        st.caption(f"Tested {res['start']} to {res['end']} over {res['n_periods']} rebalances, "
                   f"{n_cos} companies, top {top_n_used} held. Starting value 100.")
        figb = px.line(res["curves"], labels={"value": "Value (start = 100)", "index": "", "variable": ""})
        figb.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(figb, width="stretch")

        stt = res["stats"]
        st.dataframe(pd.DataFrame({
            "Total return": stt["Total return"].map(pct),
            "Return per year (CAGR)": stt["CAGR"].map(pct),
            "Volatility": stt["Volatility"].map(pct),
            "Sharpe": stt["Sharpe"].map(lambda v: f"{v:.2f}"),
            "Worst fall": stt["Max drawdown"].map(pct),
        }), width="stretch")

        s_cagr = stt.loc[bt.STRATEGY, "CAGR"]
        st.markdown("**What this tells us**")
        st.write(f"• **Versus Nifty 50:** {pct(s_cagr)} a year against {pct(stt.loc[bt.NIFTY, 'CAGR'])}. "
                 f"It beat the Nifty in {res['hit_vs_nifty']:.0%} of periods.")
        st.write(f"• **Versus holding all {n_cos} companies equally:** {pct(stt.loc[bt.UNIVERSE, 'CAGR'])} a year. "
                 f"This is the fairest comparison, because it shows what the ranking itself adds. "
                 f"It won in {res['hit_vs_universe']:.0%} of periods.")
        st.write(f"• **Versus luck (before costs):** the ranking's picks earned {pct(res['strat_gross_cagr'])} a year "
                 f"before costs and beat {res['pct_beat_random']:.0%} of {res['n_random']} random "
                 f"{top_n_used}-stock portfolios (median random portfolio: {pct(res['random_median'])} a year). "
                 "Costs are left out here so that this isolates stock-picking ability.")
        strong = res["pct_beat_random"] >= 0.90 and abs(res["t_stat"]) > 2 and s_cagr > stt.loc[bt.UNIVERSE, "CAGR"]
        st.write(f"• **Statistical strength:** t-statistic {res['t_stat']:.2f} over {res['n_periods']} periods. "
                 "Roughly 2 or more is needed before a difference is hard to blame on luck.")
        if strong:
            st.success("In this sample the ranking beat luck and the equal-weight basket with reasonable statistical "
                       "support. That is encouraging but not proof, because of the limits below.")
        else:
            st.warning("No convincing evidence in this sample that the ranking adds value beyond simply holding "
                       "these companies. Treat it as a risk screen, not a way to pick winners.")
        st.caption(f"Average turnover: {res['avg_turnover']:.0%} of the portfolio traded per rebalance.")
        with st.expander("What the ranking held at each rebalance"):
            st.dataframe(res["holdings"], width="stretch", hide_index=True)
        st.caption("Limits: the companies are today's large caps, so weak or delisted companies are missing "
                   "(survivorship bias makes results look better than reality). Only about 4 years can be tested "
                   "(1 year is needed to warm up the signals). The tail-risk input here is a simple historical "
                   "measure, not the app's simulation. Taxes and price impact are ignored. Past results do not "
                   "predict future ones.")

# ---------- tab 4: how it works ----------
with tab_how:
    st.markdown("""
**1. Stop-loss from the stock's normal wiggle.** We measure the Average True Range (typical daily price
movement) and set the stop at a multiple of it, so everyday noise doesn't trigger it.

**2. Position size from your loss limit and concentration cap.** Start with `max loss ÷ stop distance`,
then shrink it using the simulated bad case (which includes gaps past the stop) so the chance of losing
more than your limit stays near the level you choose. No single stock may exceed the max share of capital,
and shares are rounded down to whole shares. The check uses a separate set of simulations from the sizing.

**3. Monte Carlo simulation.** We replay 4,000 random futures built from real past trading days (same days
for all stocks, so correlations are kept), apply the stop-loss, and read off the bad, typical and good cases.

**4. Value at Risk / Expected Shortfall.** The loss you'd only exceed in 5% of historical periods, and the
average loss inside that worst 5%.

**5. Ranking.** Momentum, Sharpe ratio and tail risk, turned into percentile ranks and averaged.

**6. Backtest.** Replays the ranking month by month using only the data available at the time, and compares it with the Nifty, with holding everything equally, and with random picks.

**Limits.** Past behaviour is not the future; sudden news or gaps can jump past a stop-loss; the assumed
yearly return is a conservative placeholder until we add an ML forecasting layer.
""")