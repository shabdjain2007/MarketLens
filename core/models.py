"""Model training and evaluation. Time-ordered split with a purge gap; no shuffling, no leakage."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import DataError, DataSource, load_prices
from .features import FEATURES, add_indicators, feature_matrix, make_labels

CLASS_NAMES = {0: "SELL", 1: "HOLD", 2: "BUY"}
SEED = 42


@dataclass
class Context:
    ticker: str
    ds: DataSource
    prices: pd.DataFrame          # OHLCV plus indicators
    horizon: int
    k: float
    features: list
    X_all: pd.DataFrame           # every row with features (last rows have no outcome yet)
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    r_train: pd.Series
    r_test: pd.Series
    pipes: dict                   # name -> sklearn Pipeline(scaler, classifier)
    metrics: pd.DataFrame
    confusion: dict
    reg: Pipeline
    reg_metrics: dict
    reg_test_pred: pd.Series
    interval: tuple               # (q10, q90) of out-of-sample residuals
    memo: dict = field(default_factory=dict)


def _pipe(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def train(prices: pd.DataFrame, ds: DataSource, ticker: str, horizon: int, k: float) -> Context:
    d = add_indicators(prices)
    X_all = feature_matrix(d)
    lab = make_labels(d, horizon, k).reindex(X_all.index)
    known = lab.dropna(subset=["label"])
    if len(known) < 300:
        raise DataError(f"Only {len(known)} labelled observations. At least 300 are needed; use a longer history.")
    cut = int(len(known) * 0.8)
    tr, te = known.iloc[: cut - horizon], known.iloc[cut:]   # purge gap of `horizon` rows
    Xtr, Xte = X_all.loc[tr.index], X_all.loc[te.index]
    ytr, yte = tr["label"].astype(int), te["label"].astype(int)
    if ytr.nunique() < 3:
        raise DataError("Training data lacks one of SELL/HOLD/BUY classes. Lower the threshold or use more history.")

    pipes = {
        "Random Forest": _pipe(RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=10, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1)),
        "Logistic Regression": _pipe(LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")),
    }
    majority = ytr.mode()[0]
    rows, cms = [], {}
    for name, p in pipes.items():
        p.fit(Xtr, ytr)
        pred = p.predict(Xte)
        cms[name] = confusion_matrix(yte, pred, labels=[0, 1, 2])
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Balanced accuracy": balanced_accuracy_score(yte, pred),
                     "Macro F1": f1_score(yte, pred, average="macro"),
                     "Majority-class baseline": float((yte == majority).mean()),
                     "Test observations": len(yte)})
    reg = _pipe(RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=15,
                                      random_state=SEED, n_jobs=-1))
    reg.fit(Xtr, tr["fwd_ret"])
    rp = pd.Series(reg.predict(Xte), index=Xte.index)
    resid = te["fwd_ret"] - rp
    rm = {
        "RMSE": float(np.sqrt(mean_squared_error(te["fwd_ret"], rp))),
        "MAE": float(mean_absolute_error(te["fwd_ret"], rp)),
        "R2": float(r2_score(te["fwd_ret"], rp)),
        "Baseline RMSE (predict training mean)": float(np.sqrt(mean_squared_error(te["fwd_ret"], np.full(len(te), tr["fwd_ret"].mean())))),
        "Directional accuracy": float((np.sign(rp) == np.sign(te["fwd_ret"])).mean()),
    }
    return Context(ticker, ds, d, horizon, k, FEATURES, X_all, Xtr, Xte, ytr, yte,
                   tr["fwd_ret"], te["fwd_ret"], pipes, pd.DataFrame(rows), cms, reg, rm, rp,
                   (float(resid.quantile(0.10)), float(resid.quantile(0.90))))


@st.cache_resource(ttl=3600, show_spinner="Loading data and training models")
def get_context(ticker: str, source: str, years: int, horizon: int, k: float,
                upload: bytes | None, upload_name: str | None) -> Context:
    prices, ds = load_prices(ticker, source, years, upload, upload_name)
    return train(prices, ds, ticker, horizon, k)


# ------------------------------------------------------------ latest signal
def latest_x(ctx: Context) -> pd.DataFrame:
    return ctx.X_all.iloc[[-1]]


def best_model(ctx: Context) -> str:
    """Model with the highest balanced accuracy on the unseen test period."""
    return str(ctx.metrics.sort_values("Balanced accuracy", ascending=False).iloc[0]["Model"])


def recommendation(ctx: Context, model_name: str | None = None) -> dict:
    model_name = model_name or best_model(ctx)
    x = latest_x(ctx)
    p = ctx.pipes[model_name].predict_proba(x)[0]
    pred_ret = float(ctx.reg.predict(x)[0])
    return {"model": model_name, "probs": dict(zip(["SELL", "HOLD", "BUY"], p)), "rec": CLASS_NAMES[int(np.argmax(p))],
            "pred_ret": pred_ret, "date": x.index[0]}


def indicator_signals(ctx: Context) -> list[dict]:
    """Rule-based reading of the latest indicators: +1 bullish, -1 bearish, 0 neutral."""
    r = ctx.prices.iloc[-1]
    def s(v): return "Bullish" if v > 0 else "Bearish" if v < 0 else "Neutral"
    sigs = [
        ("Trend: close vs 50-day average", int(np.sign(r.Close - r.SMA50)) if pd.notna(r.SMA50) else 0, f"{r.Close / r.SMA50 - 1:+.2%}"),
        ("Momentum: MACD histogram", int(np.sign(r.MACD_hist)), f"{r.MACD_hist:+.3f}"),
        ("RSI (14)", 1 if r.RSI < 30 else -1 if r.RSI > 70 else 0, f"{r.RSI:.1f}"),
        ("Bollinger %B", 1 if (r.Close - r.BB_lo) / (r.BB_up - r.BB_lo) < 0.1 else -1 if (r.Close - r.BB_lo) / (r.BB_up - r.BB_lo) > 0.9 else 0,
         f"{(r.Close - r.BB_lo) / (r.BB_up - r.BB_lo):.2f}"),
        ("20-day return", int(np.sign(ctx.X_all['ret_20d'].iloc[-1])), f"{ctx.X_all['ret_20d'].iloc[-1]:+.2%}"),
    ]
    return [{"Indicator": n, "Reading": v, "Signal": s(sg), "_sg": sg} for n, sg, v in sigs]


def risk_metrics(prices: pd.DataFrame) -> dict:
    r = prices["Close"].pct_change().dropna()
    yr = prices["Close"].iloc[-252:]
    dd = (yr / yr.cummax() - 1).min()
    return {"Annualised volatility": r.iloc[-252:].std() * np.sqrt(252),
            "Max drawdown (1y)": dd,
            "1-day historical VaR (95%)": float(np.quantile(r.iloc[-504:], 0.05)),
            "ATR as share of price": float(prices["ATR"].iloc[-1] / prices["Close"].iloc[-1])}
