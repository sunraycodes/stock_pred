"""
data.py  -  everything that talks to the internet (Yahoo Finance via yfinance).
Results are cached so the app doesn't re-download on every click.
"""
import pandas as pd
import streamlit as st
import yfinance as yf

# Starter list of large NSE companies. Users can also type any other ticker.
COMPANIES = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India": "SBIN.NS",
    "ITC": "ITC.NS",
    "Larsen & Toubro": "LT.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "Wipro": "WIPRO.NS",
}

MARKET_TICKER = "^NSEI"  # Nifty 50 index, used to measure beta


def _field(raw: pd.DataFrame, name: str, tickers: list) -> pd.DataFrame:
    df = raw[name]
    if isinstance(df, pd.Series):  # older yfinance returns a Series for 1 ticker
        df = df.to_frame(tickers[0])
    return df


@st.cache_data(ttl=3600, show_spinner="Downloading price data...")
def load_market_data(tickers: tuple, period: str = "5y"):
    """Returns (close, high, low, failed_tickers). Prices are split/dividend adjusted."""
    all_tickers = list(tickers) + [MARKET_TICKER]
    raw = yf.download(all_tickers, period=period, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("No data came back from Yahoo Finance. Check your internet connection.")

    close = _field(raw, "Close", all_tickers)
    high = _field(raw, "High", all_tickers)
    low = _field(raw, "Low", all_tickers)

    failed = [t for t in all_tickers if t not in close.columns or close[t].dropna().empty]
    keep = [t for t in all_tickers if t not in failed]
    close, high, low = close[keep], high[keep], low[keep]

    # NSE holidays are shared, so only tiny gaps need filling
    close = close.ffill(limit=3).dropna(how="all")
    high = high.ffill(limit=3).reindex(close.index)
    low = low.ffill(limit=3).reindex(close.index)
    return close, high, low, [f for f in failed if f != MARKET_TICKER]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_fundamentals(ticker: str) -> dict:
    """A few basic company facts. Yahoo sometimes leaves these blank - that's fine."""
    try:
        info = yf.Ticker(ticker).info
    except Exception:
        return {}
    fields = {
        "Sector": "sector",
        "Market cap (₹)": "marketCap",
        "P/E ratio": "trailingPE",
        "Debt / equity": "debtToEquity",
        "Return on equity": "returnOnEquity",
        "Earnings growth": "earningsGrowth",
        "Dividend yield": "dividendYield",
    }
    return {label: info.get(key) for label, key in fields.items()}