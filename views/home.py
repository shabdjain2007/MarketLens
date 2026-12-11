import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.data import company_info, market_overview
from core.models import recommendation

ctx = st.session_state["ctx"]
df, C = ctx.prices, T.C
info = company_info(ctx.ticker) if ctx.ds.kind == "yahoo" else {}
name = info.get("name") or ctx.ticker
meta = " | ".join(str(v) for v in (info.get("sector"), info.get("industry")) if v)
T.page_header(f"{name} ({ctx.ticker})", meta or ctx.ds.detail, ctx.ds)

last, prev = df["Close"].iloc[-1], df["Close"].iloc[-2]
yr = df.iloc[-252:]
chg = last / prev - 1
T.tiles([("Last close", T.money(last), T.pct(chg), T.tone_of(chg)),
         ("52-week high", T.money(yr["High"].max())), ("52-week low", T.money(yr["Low"].min())),
         ("Average volume (20d)", f"{df['VolAvg20'].iloc[-1]:,.0f}"),
         ("As of", str(df.index[-1].date()))])

T.section("Market overview", "Index levels from Yahoo Finance, refreshed every 15 minutes.")
if ctx.ds.kind != "yahoo":
    T.callout("Market overview is only shown with the Yahoo Finance source, so that every figure is real and attributable.")
else:
    mo = market_overview()
    if mo:
        T.tiles([(m["name"], f"{m['last']:,.2f}", T.pct(m["chg"]), T.tone_of(m["chg"])) for m in mo])
    else:
        T.callout("Index data could not be retrieved. Check the connection.", "warn")

T.section("Price history", f"Close price. Source: {ctx.ds.detail}")
fig = go.Figure(go.Scatter(x=df.index, y=df["Close"], line=dict(color=C["accent"], width=1.8),
                           fill="tozeroy", fillcolor="rgba(54,201,180,0.06)", name="Close"))
fig.update_yaxes(rangemode="normal")
fig.update_xaxes(rangeselector=dict(buttons=[dict(count=m, label=l, step="month", stepmode="backward")
                                             for m, l in [(1, "1M"), (6, "6M"), (12, "1Y"), (36, "3Y")]] + [dict(step="all", label="All")],
                                     bgcolor=C["elev"], activecolor=C["accent"], font=dict(color=C["text"])))
fig.update_layout(height=380, showlegend=False)
T.show(fig, "home_price")

T.section("Key indicators", "Computed from the price series above.")
r = df.iloc[-1]
T.tiles([("RSI (14)", f"{r.RSI:.1f}"), ("Close vs 50-day average", T.pct(r.Close / r.SMA50 - 1), None, T.tone_of(r.Close / r.SMA50 - 1)),
         ("MACD histogram", f"{r.MACD_hist:+.3f}", None, T.tone_of(r.MACD_hist)),
         ("Volatility (20d, annualised)", T.pct(r.Vol20 * 252 ** 0.5, 1, False)),
         ("ATR share of price", T.pct(r.ATR / r.Close, 2, False))])

a, b = st.columns([1, 2])
rec = recommendation(ctx)
with a:
    T.section("Latest model recommendation")
    st.markdown(T.signal_block(rec["rec"], f"Best model: {rec['model']} | {ctx.horizon}-day | {rec['date'].date()}"), unsafe_allow_html=True)
with b:
    T.section("Model performance summary", f"Out-of-sample test period, {ctx.X_test.index[0].date()} to {ctx.X_test.index[-1].date()}. Data: {ctx.ds.label}.")
    m = ctx.metrics.copy()
    for c in ["Accuracy", "Balanced accuracy", "Macro F1", "Majority-class baseline"]:
        m[c] = m[c].map(lambda v: f"{v:.1%}")
    T.table(m)

T.section("Analytical modules")
cols = st.columns(4)
for col, (p, l) in zip(cols, [("views/analysis.py", "Stock analysis"), ("views/prediction.py", "Prediction"),
                              ("views/recommendation.py", "Recommendation"), ("views/lab.py", "Explainability Lab")]):
    with col:
        st.page_link(p, label=l)
