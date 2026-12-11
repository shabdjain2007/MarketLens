"""Data access. Every dataset carries a DataSource so the UI can always show its origin.

Authentic sources: Yahoo Finance (yfinance) and Kaggle CSV files.
Synthetic data is never used silently; it must be chosen explicitly and is labelled everywhere.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

KAGGLE_DIR = Path(__file__).resolve().parent.parent / "data" / "kaggle"


class DataError(Exception):
    """Raised with a message that tells the user how to fix the problem."""


@dataclass(frozen=True)
class DataSource:
    kind: str          # 'yahoo' | 'kaggle' | 'synthetic'
    label: str         # short text for badges
    authentic: bool
    detail: str        # long description for captions


def parse_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise a Kaggle-style OHLCV table (Date, Open, High, Low, Close, Volume)."""
    cols = {str(c).lower().strip(): c for c in raw.columns}
    date_col = next((cols[k] for k in ("date", "datetime", "timestamp", "time") if k in cols), None)
    if date_col is None:
        raise DataError("No date column found. Expected a column named Date.")
    data = {}
    for k in ("open", "high", "low", "close", "volume"):
        if k not in cols:
            raise DataError(f"Missing column '{k}'. Expected Date, Open, High, Low, Close, Volume.")
        data[k.title()] = pd.to_numeric(raw[cols[k]], errors="coerce")
    df = pd.DataFrame(data)
    idx = pd.DatetimeIndex(pd.to_datetime(raw[date_col], errors="coerce", utc=True)).tz_convert(None)
    df.index = idx
    df = df[~df.index.isna()].sort_index().dropna()
    df = df[~df.index.duplicated(keep="last")]
    return df


def _yahoo(ticker: str, years: int) -> tuple[pd.DataFrame, DataSource]:
    try:
        import yfinance as yf
        raw = yf.download(ticker, period=f"{years}y", interval="1d", auto_adjust=True, progress=False)
    except Exception as exc:  # network, rate limit, bad symbol
        raise DataError(f"Yahoo Finance request failed: {exc}. Check the connection or use a Kaggle CSV.") from exc
    if raw is None or raw.empty:
        raise DataError(f"Yahoo Finance returned no rows for '{ticker}'. Check the ticker symbol.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    ds = DataSource("yahoo", "Yahoo Finance",  True,
                    f"Yahoo Finance via yfinance, daily, adjusted for splits and dividends, "
                    f"{df.index[0].date()} to {df.index[-1].date()} ({len(df)} sessions).")
    return df, ds


def _kaggle(ticker: str, upload: bytes | None, upload_name: str | None) -> tuple[pd.DataFrame, DataSource]:
    if upload:
        raw, name = pd.read_csv(io.BytesIO(upload)), upload_name or "uploaded file"
    else:
        path = KAGGLE_DIR / f"{ticker.upper()}.csv"
        if not path.exists():
            raise DataError(f"No Kaggle file for {ticker}. Upload a CSV in the sidebar or place it at data/kaggle/{ticker.upper()}.csv.")
        raw, name = pd.read_csv(path), path.name
    df = parse_ohlcv(raw)
    ds = DataSource("kaggle", f"Kaggle CSV ({name})", True,
                    f"Kaggle dataset file {name}, {df.index[0].date()} to {df.index[-1].date()} ({len(df)} sessions).")
    return df, ds


def _synthetic(years: int, seed: int = 11) -> tuple[pd.DataFrame, DataSource]:
    n = int(252 * years)
    rng = np.random.default_rng(seed)
    vol = 0.009 + 0.006 * np.abs(np.sin(np.linspace(0, 14, n)))
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.lognormal(15, 0.3, n)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)
    ds = DataSource("synthetic", "Synthetic", False,
                    "Random-walk data generated for controlled testing only. It contains no real market information.")
    return df, ds


def load_prices(ticker: str, source: str, years: int, upload: bytes | None = None,
                upload_name: str | None = None) -> tuple[pd.DataFrame, DataSource]:
    if source == "yahoo":
        return _yahoo(ticker, years)
    if source == "kaggle":
        return _kaggle(ticker, upload, upload_name)
    if source == "synthetic":
        return _synthetic(years)
    raise DataError(f"Unknown data source: {source}")


@st.cache_data(ttl=3600, show_spinner=False)
def company_info(ticker: str) -> dict:
    try:
        import yfinance as yf
        i = yf.Ticker(ticker).info
        return {"name": i.get("longName") or i.get("shortName"), "sector": i.get("sector"),
                "industry": i.get("industry"), "currency": i.get("currency"), "market_cap": i.get("marketCap")}
    except Exception:
        return {}


INDICES = {"S&P 500": "^GSPC", "Nasdaq Composite": "^IXIC", "Dow Jones": "^DJI", "Nifty 50": "^NSEI", "VIX": "^VIX"}


@st.cache_data(ttl=900, show_spinner=False)
def market_overview() -> list[dict]:
    out = []
    try:
        import yfinance as yf
        for name, sym in INDICES.items():
            c = yf.Ticker(sym).history(period="7d")["Close"].dropna()
            if len(c) >= 2:
                out.append({"name": name, "last": float(c.iloc[-1]), "chg": float(c.iloc[-1] / c.iloc[-2] - 1)})
    except Exception:
        pass
    return out
