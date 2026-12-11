import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import theme as T

ctx = st.session_state["ctx"]
C = T.C
T.page_header("Stock analysis", f"{ctx.ticker} price action, trend, volume and momentum indicators.", ctx.ds)

c1, c2, c3 = st.columns([2, 3, 2])
rng = c1.select_slider("Date range", ["1M", "3M", "6M", "1Y", "3Y", "All"], value="1Y")
overlays = c2.multiselect("Overlays", ["SMA20", "SMA50", "SMA200", "Bollinger bands"], default=["SMA20", "SMA50"])
days = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "All": len(ctx.prices)}[rng]
d = ctx.prices.iloc[-days:]

fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.52, 0.14, 0.17, 0.17])
fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price",
                             increasing_line_color=C["pos"], decreasing_line_color=C["neg"]), 1, 1)
for n, col in [("SMA20", C["accent"]), ("SMA50", C["gold"]), ("SMA200", C["text2"])]:
    if n in overlays:
        fig.add_trace(go.Scatter(x=d.index, y=d[n], name=n, line=dict(color=col, width=1.4)), 1, 1)
if "Bollinger bands" in overlays:
    for n in ("BB_up", "BB_lo"):
        fig.add_trace(go.Scatter(x=d.index, y=d[n], name="Bollinger", showlegend=n == "BB_up",
                                 line=dict(color=C["text2"], width=1, dash="dot")), 1, 1)
hi, lo = d["High"].idxmax(), d["Low"].idxmin()
fig.add_trace(go.Scatter(x=[hi], y=[d.High[hi]], mode="markers+text", text=[f"High {d.High[hi]:.2f}"], textposition="top center",
                         marker=dict(color=C["gold"], size=8, symbol="triangle-down"), showlegend=False), 1, 1)
fig.add_trace(go.Scatter(x=[lo], y=[d.Low[lo]], mode="markers+text", text=[f"Low {d.Low[lo]:.2f}"], textposition="bottom center",
                         marker=dict(color=C["gold"], size=8, symbol="triangle-up"), showlegend=False), 1, 1)
fig.add_trace(go.Bar(x=d.index, y=d.Volume, marker_color=C["border"], name="Volume", showlegend=False), 2, 1)
fig.add_trace(go.Scatter(x=d.index, y=d.RSI, line=dict(color=C["accent"], width=1.4), name="RSI", showlegend=False), 3, 1)
for lvl in (30, 70):
    fig.add_hline(y=lvl, line_color=C["border"], line_dash="dot", row=3, col=1)
fig.add_trace(go.Bar(x=d.index, y=d.MACD_hist, marker_color=[C["pos"] if v >= 0 else C["neg"] for v in d.MACD_hist],
                     name="MACD histogram", showlegend=False), 4, 1)
fig.add_trace(go.Scatter(x=d.index, y=d.MACD, line=dict(color=C["accent"], width=1.2), showlegend=False), 4, 1)
fig.add_trace(go.Scatter(x=d.index, y=d.MACD_signal, line=dict(color=C["gold"], width=1.2), showlegend=False), 4, 1)
fig.update_yaxes(title_text="Price", row=1, col=1); fig.update_yaxes(title_text="Volume", row=2, col=1)
fig.update_yaxes(title_text="RSI", row=3, col=1); fig.update_yaxes(title_text="MACD", row=4, col=1)
fig.update_xaxes(rangeslider_visible=False)
fig.update_layout(height=820, legend=dict(orientation="h", y=1.04), hovermode="x unified")
T.show(fig, "analysis")
st.caption(f"Window high {d.High.max():.2f} on {hi.date()}, low {d.Low.min():.2f} on {lo.date()}. Source: {ctx.ds.detail}")
with st.expander("Indicator table (latest 20 sessions)"):
    T.table(d[["Close", "SMA20", "SMA50", "RSI", "MACD_hist", "ATR"]].tail(20).round(3).reset_index())
