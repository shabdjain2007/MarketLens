"""Technical indicators, model features and BUY/HOLD/SELL labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["ret_1d", "ret_5d", "ret_10d", "ret_20d", "sma20_gap", "sma50_gap",
            "rsi_14", "macd_hist", "bb_pctb", "vol_20d", "atr_pct", "volume_ratio"]

DESCRIPTIONS = {
    "ret_1d": "Return over the last trading day.",
    "ret_5d": "Return over the last 5 trading days (short-term momentum).",
    "ret_10d": "Return over the last 10 trading days.",
    "ret_20d": "Return over the last 20 trading days (about one month).",
    "sma20_gap": "Close relative to its 20-day moving average. Positive means above the average.",
    "sma50_gap": "Close relative to its 50-day moving average (medium-term trend).",
    "rsi_14": "Relative Strength Index, 14 days. Above 70 is often read as overbought, below 30 as oversold.",
    "macd_hist": "MACD histogram divided by price. Positive means MACD is above its signal line.",
    "bb_pctb": "Position inside the 20-day Bollinger Bands. 0 is the lower band, 1 the upper band.",
    "vol_20d": "Standard deviation of daily returns over 20 days (realised volatility).",
    "atr_pct": "Average True Range as a share of price (typical daily range).",
    "volume_ratio": "Today's volume divided by its 20-day average.",
}

LABEL_NAMES = {0: "SELL", 1: "HOLD", 2: "BUY"}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["Ret1"] = c.pct_change()
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD"] = macd
    d["MACD_signal"] = macd.ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    sd = c.rolling(20).std()
    d["BB_up"], d["BB_lo"] = d["SMA20"] + 2 * sd, d["SMA20"] - 2 * sd
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["Vol20"] = d["Ret1"].rolling(20).std()
    d["VolAvg20"] = v.rolling(20).mean()
    return d


def feature_matrix(d: pd.DataFrame) -> pd.DataFrame:
    c = d["Close"]
    f = pd.DataFrame(index=d.index)
    f["ret_1d"] = d["Ret1"]
    f["ret_5d"], f["ret_10d"], f["ret_20d"] = c.pct_change(5), c.pct_change(10), c.pct_change(20)
    f["sma20_gap"], f["sma50_gap"] = c / d["SMA20"] - 1, c / d["SMA50"] - 1
    f["rsi_14"] = d["RSI"]
    f["macd_hist"] = d["MACD_hist"] / c
    f["bb_pctb"] = (c - d["BB_lo"]) / (d["BB_up"] - d["BB_lo"])
    f["vol_20d"] = d["Vol20"]
    f["atr_pct"] = d["ATR"] / c
    f["volume_ratio"] = d["Volume"] / d["VolAvg20"]
    return f.replace([np.inf, -np.inf], np.nan).dropna()[FEATURES]


def make_labels(d: pd.DataFrame, horizon: int, k: float) -> pd.DataFrame:
    """Forward return over `horizon` days and a volatility-scaled BUY/HOLD/SELL label.

    The threshold uses only trailing volatility known at the time, so labels are causal.
    The final `horizon` rows have no outcome yet and get NaN labels.
    """
    fwd = d["Close"].shift(-horizon) / d["Close"] - 1
    thr = k * d["Vol20"] * np.sqrt(horizon)
    label = pd.Series(np.where(fwd > thr, 2.0, np.where(fwd < -thr, 0.0, 1.0)), index=d.index)
    label[fwd.isna() | thr.isna()] = np.nan
    return pd.DataFrame({"fwd_ret": fwd, "thr": thr, "label": label})
