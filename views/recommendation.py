import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.models import best_model, indicator_signals, recommendation, risk_metrics

ctx = st.session_state["ctx"]
C = T.C
T.page_header("Recommendation", f"Model signal for {ctx.ticker} over the next {ctx.horizon} trading days, with supporting and opposing evidence.", ctx.ds)

best = best_model(ctx)
other = [m for m in ctx.pipes if m != best][0]
rf, lr = recommendation(ctx, best), recommendation(ctx, other)
a, b, c = st.columns([1.2, 1, 1])
a.markdown(T.signal_block(rf["rec"], f"Best model: {best} | {rf['date'].date()}"), unsafe_allow_html=True)
b.markdown(T.tile_html("Predicted return", T.pct(rf["pred_ret"]), f"{ctx.horizon}-day regressor", T.tone_of(rf["pred_ret"])), unsafe_allow_html=True)
agree = rf["rec"] == lr["rec"]
c.markdown(T.tile_html("Model agreement", "Agree" if agree else "Disagree", f"{other}: {lr['rec']}", "pos" if agree else "neg"), unsafe_allow_html=True)

T.section("Model probabilities")
fig = go.Figure()
for name, r, col in [(best, rf, C["accent"]), (other, lr, C["gold"])]:
    fig.add_trace(go.Bar(y=["SELL", "HOLD", "BUY"], x=[r["probs"][k] for k in ("SELL", "HOLD", "BUY")], orientation="h",
                         name=name, marker_color=col, text=[f"{r['probs'][k]:.1%}" for k in ("SELL", "HOLD", "BUY")]))
fig.update_xaxes(tickformat=".0%", range=[0, 1]); fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.15))
T.show(fig, "probs")

sig = indicator_signals(ctx)
target = {"BUY": 1, "SELL": -1, "HOLD": 0}[rf["rec"]]
sup = [s for s in sig if s["_sg"] == target]
con = [s for s in sig if s["_sg"] == -target and target != 0] if target else [s for s in sig if s["_sg"] != 0]
x1, x2 = st.columns(2)
with x1:
    T.section("Supporting indicators", "Rule-based readings that point the same way as the signal.")
    T.table([{k: v for k, v in s.items() if k != "_sg"} for s in sup] or [{"Indicator": "None", "Reading": "", "Signal": ""}])
with x2:
    T.section("Contradictory signals", "Readings that point the other way.")
    T.table([{k: v for k, v in s.items() if k != "_sg"} for s in con] or [{"Indicator": "None", "Reading": "", "Signal": ""}])

T.section("Risk information", "Computed from the real price history of this source.")
rm = risk_metrics(ctx.prices)
T.tiles([(k, T.pct(v, 2, False) if k != "1-day historical VaR (95%)" else T.pct(v)) for k, v in rm.items()])
T.callout("A model signal is a statistical output with limited out-of-sample skill, not investment advice. "
          "See model performance on the Overview page and the explanation in the Explainability Lab.")
st.page_link("views/lab.py", label="Open this prediction in the Explainability Lab")
