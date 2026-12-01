# Risk-First Investing Assistant
This guide explains what the project does, why its main parts exist, how the
calculations work, and how to run and maintain it. It describes the current
implementation; it is not investment advice or a guarantee of future results.

## What the app does

The app is a Streamlit dashboard for exploring historical risk and simulated
outcomes for selected NSE-listed stocks. It estimates stop levels, individual
and portfolio position sizes, and possible returns over a chosen holding
period. It uses historical prices and a configurable assumed drift; it does not
predict future prices with machine learning.

The app is educational only. Market gaps, news, liquidity, data errors, and
other real-world conditions can make actual results substantially different.

## Technology stack

| Technology | Use |
| --- | --- |
| Python | Application and calculation code |
| Streamlit | Interactive web interface and widget-driven reruns |
| NumPy | Return calculations, simulations, and statistics |
| pandas | Price and return time-series, tables, and data alignment |
| yfinance | Yahoo Finance market and company-fundamental data |
| Plotly Express / Graph Objects | Interactive charts |

Minimum dependency versions are listed in `requirements.txt`. Dependencies
are not pinned to exact versions.

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit UI, inputs, data preparation, orchestration, tables, and charts |
| `data.py` | Yahoo Finance downloads, ticker list, and cached market/fundamental data |
| `risk_engine.py` | Pure calculation functions; no UI or internet access |
| `requirements.txt` | Python dependency minimums |
| `test.py` | Currently a Streamlit “hello” placeholder, not an automated test suite |
| `PROJECT_GUIDE.md` | Project behavior, design notes, and dated change log |

## How a page run works

1. The sidebar collects capital, maximum loss, holding period, stocks, stop
   width, assumed annual drift, per-stock capital cap, and acceptable breach
   probability.
2. The app downloads up to five years of adjusted daily prices for selected
   stocks and the Nifty 50 index (`^NSEI`). Market data is cached for one hour.
   Company fundamentals are cached for six hours.
3. It aligns daily returns across selected stocks and requires at least 250
   shared return observations. It then calculates historical risk measures.
4. It generates two sets of 4,000 simulated paths: one set calibrates position
   sizing, and a second independent set reports outcomes.
5. It applies the stop-loss, sizes individual positions, calculates the
   portfolio allocation, and renders the Ranking, Company detail, Portfolio,
   and How it works tabs.

Streamlit reruns the script when a widget changes. The market-data cache avoids
re-downloading unchanged data; it does not cache the risk calculations.

## Inputs and what they affect

| Input | Default / choices | What it affects |
| --- | --- | --- |
| Total capital | ₹100,000; minimum ₹10,000 | Per-stock caps, total portfolio capital, and portfolio allocation |
| Maximum loss | ₹5,000; minimum ₹500 | Individual and portfolio risk budgets |
| Holding period | 1, 3, 6, or 12 months (21, 63, 126, or 252 trading days) | Simulation path length and historical VaR horizon |
| Stop width | 2× ATR; range 1×–4× | Stop distance and therefore sizing |
| Assumed annual return | 8%; range 0%–20% | Drift used in simulated paths |
| Max share of capital per stock | 40%; range 10%–100% | Hard cap on individual position sizes |
| Acceptable breach chance | 5%; choices 1%, 2%, 5%, 10% | Tail quantile used when sizing positions |
| Selected stocks | Four defaults; up to 10 | Stocks included in calculations and portfolio |

### Why changing a limit may not change every output

- **Maximum loss:** It changes position sizing and the portfolio loss-budget
  calculation. The per-stock amount is capped at `capital × max_weight`; once
  that cap is binding, increasing maximum loss will not increase the position.
  The app identifies the binding constraint in the “Size set by” column and
  displays a warning when the per-stock cap is active. Percentage returns,
  volatility, and risk ratings do not depend on the rupee loss budget.
- **Holding period:** It changes simulated and historical horizon-dependent
  outcomes. It does not change the stop price, annual volatility, momentum, or
  the amount when a separate sizing limit is binding.
- **Whole shares:** Position sizes are rounded down to whole shares, so small
  changes in a budget can leave the displayed share count and investment
  amount unchanged.

If even the “Currently using” line at the top does not reflect a changed
widget, check that the app is running from this project directory with
`streamlit run app.py`.

## Calculation notes

### Historical measures

- Annual volatility is the standard deviation of daily log returns scaled by
  `sqrt(252)`.
- Maximum drawdown is the largest peak-to-trough decline in the available
  adjusted closing-price history.
- Beta uses aligned stock and Nifty daily returns; fewer than 60 observations
  produces `NaN`.
- ATR percentage uses a 14-session Average True Range divided by the latest
  close. The stop width is ATR times the selected multiplier, clipped to
  3%–25% of price.
- Momentum is approximately six-month performance, skipping the most recent
  month. It requires at least 148 closing-price observations.
- Sharpe ratio uses up to the latest 252 simple-return observations, an
  assumed 6.5% annual risk-free rate, and requires at least 120 observations.
- Historical VaR/CVaR uses rolling multi-day historical returns when at least
  three times the horizon is available. Otherwise, it uses a
  square-root-of-time fallback.

### Simulated outcomes

`risk_engine.simulate_paths` bootstraps historical daily log returns with
replacement. The returns are demeaned and a configurable annual drift is
substituted. A sampled date is shared across stocks in each simulated step so
their historical cross-stock relationships are retained. The fixed seeds make
the sizing and reporting runs reproducible; separate seeds keep the reporting
paths independent from sizing paths.

The stop exits a simulated position on the first daily close at or below the
stop level. If a simulated close gaps below the stop, that lower close is used
as the exit value. Without a stop hit, the position is held to the end of the
selected horizon.

Reported “bad”, “typical”, and “good” outcomes are the 5th, 50th, and 95th
percentiles. Tail loss is used to size positions against the selected breach
probability.

### Position sizing and ranking

For an individual stock, the investable amount is the smaller of:

1. `maximum loss ÷ max(stop distance, simulated tail loss)`, and
2. `capital × max share per stock`.

Shares are rounded down. Portfolio allocation splits the loss budget across
selected stocks, adjusts for capital, then applies a common scale factor if the
simulated portfolio tail loss exceeds the chosen maximum loss.

The ranking score averages percentile ranks for six-month momentum,
approximately one-year Sharpe ratio, and lower simulated CVaR. It is relative
to the currently selected companies, not an absolute buy/sell rating.

## Known limitations and interpretation

- Historical data and bootstrap simulations do not predict or guarantee future
  performance.
- The simulations use daily closes. Real stops can execute at worse prices,
  particularly across gaps, and transaction costs, taxes, and liquidity are
  not modeled.
- Assumed annual drift is a user-selected scenario parameter, not a forecast.
- The detail view's historical VaR is calculated from historical returns;
  its displayed CVaR comes from simulated outcomes after stops. They are
  related risk summaries but are not calculated from the same sample.
- Fundamental-data lookup failures are treated as unavailable company basics.
- The current `test.py` is only a placeholder. There is no automated project
  test suite yet.

## Run locally

From the project directory in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If the virtual environment is already active, the activation step can be
skipped. A network connection is needed to retrieve uncached Yahoo Finance
data.

## Documentation maintenance

Update this guide whenever a change affects app behavior, calculations, data
sources, dependencies, setup, error handling, or known limitations. For each
change:

1. Update the relevant section above so it describes the current code, not the
   old behavior.
2. Add a dated entry to the change log with what changed and why.
3. Record a bug fix as a bug fix, including the user-visible symptom and the
   correction. If behavior is intentionally unchanged (for example, because a
   risk cap is binding), document that distinction rather than altering the
   safety rule just to force a visible number to move.

## Change log

### 2026-12-01

- Made the Ranking tab's holding-period impact easier to see by displaying
  period-labeled bad, typical, and good percentage returns, and stop-hit
  probability to one decimal place.
- Clarified in the UI that position size may remain unchanged when a stop-loss,
  per-stock cap, or whole-share rounding is the binding constraint. The
  underlying risk and position-sizing formulas were not changed.
