import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.models import latest_x

ctx = st.session_state["ctx"]
C = T.C
T.page_header("Prediction", f"{ctx.horizon}-trading-day return forecast from a Random Forest regressor trained on past data only.", ctx.ds)

x = latest_x(ctx)
pred = float(ctx.reg.predict(x)[0])
last, last_date = float(ctx.prices["Close"].iloc[-1]), ctx.prices.index[-1]
lo_r, hi_r = ctx.interval
fc = last * (1 + pred)
target = pd.bdate_range(last_date, periods=ctx.horizon + 1)[-1]
T.tiles([("Forecast price", T.money(fc), f"at {target.date()}", None), ("Predicted return", T.pct(pred), None, T.tone_of(pred)),
         ("Interval (10th to 90th pct)", f"{T.money(last * (1 + pred + lo_r))} to {T.money(last * (1 + pred + hi_r))}"),
         ("Horizon", f"{ctx.horizon} days"), ("Model", "Random Forest regressor")])

hist = ctx.prices["Close"].iloc[-120:]
fig = go.Figure(go.Scatter(x=hist.index, y=hist, name="Historical close", line=dict(color=C["text"], width=1.8)))
fig.add_trace(go.Scatter(x=[last_date, target], y=[last, fc], name="Forecast", mode="lines+markers",
                         line=dict(color=C["gold"], width=2, dash="dash"), marker=dict(size=[0, 9]),
                         error_y=dict(type="data", symmetric=False, array=[0, last * hi_r], arrayminus=[0, -last * lo_r], color=C["gold"])))
fig.add_vrect(x0=last_date, x1=target, fillcolor=C["gold"], opacity=0.05, line_width=0)
fig.update_layout(height=420, legend=dict(orientation="h", y=1.08), title=f"{ctx.ticker}: history and forecast")
T.show(fig, "pred")
T.callout("The interval is empirical: the 10th and 90th percentiles of the model's out-of-sample errors on the test period, "
          "added to the point forecast. It describes past error, not a guaranteed range.")

T.section("Evaluation on unseen data", f"Test period {ctx.X_test.index[0].date()} to {ctx.X_test.index[-1].date()}. Data: {ctx.ds.label}.")
m = ctx.reg_metrics
T.tiles([("RMSE", f"{m['RMSE']:.4f}"), ("Baseline RMSE", f"{m['Baseline RMSE (predict training mean)']:.4f}", "predict training mean", None),
         ("MAE", f"{m['MAE']:.4f}"), ("R-squared", f"{m['R2']:.3f}", None, T.tone_of(m['R2'])),
         ("Directional accuracy", f"{m['Directional accuracy']:.1%}")])
bt = pd.DataFrame({"Actual": ctx.r_test, "Predicted": ctx.reg_test_pred})
f2 = go.Figure([go.Scatter(x=bt.index, y=bt.Actual, name="Actual", line=dict(color=C["text2"], width=1)),
                go.Scatter(x=bt.index, y=bt.Predicted, name="Predicted", line=dict(color=C["accent"], width=1.6))])
f2.update_layout(height=340, title=f"Backtest: {ctx.horizon}-day forward return, actual vs predicted", legend=dict(orientation="h", y=1.1))
f2.update_yaxes(tickformat=".0%")
T.show(f2, "bt")
T.callout("An R-squared near zero or negative means the model explains little of the return variation beyond the average. "
          "That is a normal outcome for short-horizon market data and is reported as it is.", "warn" if m["R2"] <= 0 else "")
