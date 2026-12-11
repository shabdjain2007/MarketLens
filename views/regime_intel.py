import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core import unsupervised as U
from core import xplots as P

ctx = st.session_state["ctx"]
C = T.C
T.page_header("Regime intelligence",
              "Unsupervised structure used to judge and explain the supervised model: does it help, where is it reliable, and why is a day classed as it is. "
              "Clustering is fitted on training data only.", ctx.ds)

k = st.slider("Number of regimes", 2, 5, 3)
ex = U.experiment(ctx, k)
R = U.train_regimes(ctx, k)

# ------------------------------------------------------------ 1. does it help?
T.section("1. Does market-regime information improve the prediction?",
          "The Random Forest is retrained with the regime added as an extra feature and tested on the same unseen period.")
diff = ex["bal_with"] - ex["bal_without"]
T.tiles([("Balanced accuracy without regime", f"{ex['bal_without']:.1%}"),
         ("Balanced accuracy with regime", f"{ex['bal_with']:.1%}"),
         ("Change", f"{diff * 100:+.1f} points", None, T.tone_of(diff))])
if diff > 0.01:
    T.callout("Regime information improved out-of-sample balanced accuracy, so the clusters carry information the indicators alone did not expose.", "ok")
elif diff < -0.01:
    T.callout("Adding the regime made the model worse out of sample. The regimes describe the market but this split gives no evidence that they help prediction.", "warn")
else:
    T.callout("The change is within one percentage point, which is within noise for a test set of this size. No evidence that regimes help prediction.")

# ------------------------------------------------------------ 2. where reliable?
T.section(f"2. Where is the {ex['best']} reliable?",
          "Accuracy of the best model on test days in each regime, against the accuracy of always guessing that regime's most common outcome.")
pr = ex["per_regime"]
fig = go.Figure([go.Bar(x=pr["regime"], y=pr["accuracy"], name="Model accuracy", marker_color=C["accent"],
                        text=[f"{d} days" for d in pr["days"]], textposition="outside"),
                 go.Bar(x=pr["regime"], y=pr["baseline"], name="Majority-class baseline", marker_color=C["border"])])
fig.update_layout(barmode="group", height=340, legend=dict(orientation="h", y=1.12)); fig.update_yaxes(tickformat=".0%", range=[0, 1])
T.show(fig, "regacc")
an = ex["anom"]
T.tiles([("Accuracy on normal test days", f"{an['acc_norm']:.1%}"),
         ("Accuracy on anomalous test days", "n/a" if np.isnan(an["acc_anom"]) else f"{an['acc_anom']:.1%}", f"{an['n_anom']} anomalous days", None)])
T.callout("Regimes where the model does not beat the baseline are regimes where its signal should not be relied on. "
          "Anomalous days are by definition unlike the training history, so the model is extrapolating there.")

# ------------------------------------------------------------ 3. selected day
T.section("3. Why is a day assigned to its regime, and is it unusual?",
          "Both answers are exact decompositions of the clustering and anomaly models, not approximations.")
lab = f"Latest ({ctx.X_all.index[-1].date()})"
sel = st.selectbox("Day", [lab] + [str(d.date()) for d in ctx.X_test.index[::-1]])
x = ctx.X_all.iloc[[-1]] if sel == lab else ctx.X_test.loc[[pd.Timestamp(sel)]]
d = U.explain_day(ctx, k, x)
T.tiles([("Assigned regime", f"Regime {d['regime'] + 1}", d["names"][d["regime"]].split(": ")[1], None),
         ("Runner-up regime", f"Regime {d['runner_up'] + 1}", f"distance advantage {d['advantage']:.2f}", None),
         ("Anomalous", "Yes" if d["anomaly"] else "No", f"score {d['score']:.3f}", "neg" if d["anomaly"] else "pos")])
a, b = st.columns(2)
with a:
    T.show(P.signed_bar(d["contrib"], f"Why Regime {d['regime'] + 1} rather than Regime {d['runner_up'] + 1}",
                        "Reduction in squared distance (positive favours assigned regime)"), "whyreg")
with b:
    T.show(P.signed_bar(d["z"], "How unusual is each feature today", "Standard deviations from training mean"), "z")

# ------------------------------------------------------------ 4. verdict
pipe = ctx.pipes[ex["best"]]
probs = pipe.predict_proba(x)[0]
margin = float(np.sort(probs)[-1] - np.sort(probs)[-2])
row = pr.iloc[d["regime"]]
weak = (not np.isnan(row["accuracy"])) and row["accuracy"] <= row["baseline"]
flags = []
if d["anomaly"]: flags.append("the day is anomalous relative to training history")
if weak: flags.append(f"the model did not beat the baseline in {d['names'][d['regime']].split(': ')[0]} on the test period")
if margin < 0.10: flags.append(f"the top two class probabilities differ by only {margin:.1%}")
T.section("4. Reliability verdict for this day")
if flags:
    T.callout("Use extra caution: " + "; ".join(flags) + ".", "warn")
else:
    T.callout(f"No reliability flags: the day is typical, the model beat the baseline in this regime, and the probability margin is {margin:.1%}. "
              "This does not guarantee the prediction is correct.", "ok")
st.page_link("views/lab.py", label="Explain the model prediction for this day in the Explainability Lab")
