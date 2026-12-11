import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core import unsupervised as U

ctx = st.session_state["ctx"]
C = T.C
COLORS = [C["accent"], C["gold"], "#6C8EAD", C["text2"], "#C9A7A0", "#5C7F6E"]
T.page_header("Market regimes and anomalies",
              f"Unsupervised learning on the same 12 indicators for {ctx.ticker}: PCA, K-Means clustering and Isolation Forest. "
              "These methods use no BUY/HOLD/SELL labels and are descriptive only.", ctx.ds)

sw = U.silhouette_sweep(ctx)
best_k = int(sw.sort_values("silhouette", ascending=False).iloc[0]["k"])
c1, c2 = st.columns(2)
k = c1.slider("Number of regimes (K-Means)", 2, 6, best_k, help=f"Highest silhouette score at k = {best_k}.")
cont = c2.slider("Expected share of anomalous days", 0.01, 0.10, 0.03, 0.01)
r = U.run(ctx, k, cont)
reg, P = r["regime"], r["P"]
now = int(reg.iloc[-1])

T.tiles([("Current regime", f"Regime {now + 1}", r["names"][now].split(": ")[1], None),
         ("Latest day anomalous", "Yes" if r["flag"].iloc[-1] else "No", f"score {r['score'].iloc[-1]:.3f}", "neg" if r["flag"].iloc[-1] else "pos"),
         ("Silhouette (chosen k)", f"{r['silhouette']:.3f}"),
         ("PCA variance, 2 components", f"{r['pca'].explained_variance_ratio_[:2].sum():.1%}")])

t1, t2, t3, t4 = st.tabs(["Regimes over time", "PCA projection", "Anomalies", "Regimes and model labels"])

with t1:
    T.section("K-Means regimes on the price chart", "Each trading day is assigned to the nearest cluster centre in standardised feature space. Regime 1 is always the calmest.")
    px = ctx.prices["Close"].reindex(reg.index)
    fig = go.Figure(go.Scatter(x=px.index, y=px, mode="lines", line=dict(color=C["border"], width=1), showlegend=False, hoverinfo="skip"))
    for g in range(k):
        m = reg == g
        fig.add_trace(go.Scatter(x=px.index[m], y=px[m], mode="markers", marker=dict(size=4, color=COLORS[g]), name=r["names"][g]))
    fig.update_layout(height=420, legend=dict(orientation="h", y=1.12))
    T.show(fig, "regime_price")
    a, b = st.columns([3, 2])
    with a:
        T.section("Regime profiles", "Average feature values per regime.")
        prof = r["profile"].copy()
        prof.index = [r["names"][i] for i in prof.index]
        prof["share"] = prof["share"].map("{:.1%}".format)
        T.table(prof.round(4).reset_index().rename(columns={"index": "Regime"}))
    with b:
        T.section("Choosing k", "Higher silhouette means better-separated clusters.")
        f = go.Figure(go.Bar(x=sw["k"], y=sw["silhouette"], marker_color=[C["gold"] if kk == best_k else C["accent"] for kk in sw["k"]]))
        f.update_xaxes(title="k", dtick=1); f.update_yaxes(title="Silhouette score")
        f.update_layout(height=300)
        T.show(f, "sil")

with t2:
    T.section("PCA projection", "Principal Component Analysis compresses the 12 correlated indicators into uncorrelated axes. Colours show the K-Means regimes.")
    a, b = st.columns([3, 2])
    with a:
        f = go.Figure()
        for g in range(k):
            m = reg == g
            f.add_trace(go.Scatter(x=P.PC1[m], y=P.PC2[m], mode="markers", marker=dict(size=5, color=COLORS[g], opacity=0.7), name=f"Regime {g + 1}"))
        f.update_xaxes(title="PC1"); f.update_yaxes(title="PC2"); f.update_layout(height=440, legend=dict(orientation="h", y=1.08))
        T.show(f, "pca")
    with b:
        ev = r["pca"].explained_variance_ratio_
        f = go.Figure(go.Bar(x=[f"PC{i + 1}" for i in range(len(ev))], y=ev, marker_color=C["accent"]))
        f.update_yaxes(tickformat=".0%", title="Explained variance"); f.update_layout(height=260, title="Scree plot")
        T.show(f, "scree")
        L = r["loadings"].copy()
        L["abs"] = L.abs().max(axis=1)
        T.table(L.sort_values("abs", ascending=False).drop(columns="abs").round(3).reset_index().rename(columns={"index": "Feature"}))
    st.caption("Loadings show which indicators define each axis. Large positive and negative loadings on the same axis mean those features move in opposite directions.")

with t3:
    T.section("Anomaly detection with Isolation Forest", "Days that are easy to isolate with random splits are unusual relative to the rest of the history.")
    px = ctx.prices["Close"].reindex(reg.index)
    fl = r["flag"]
    f = go.Figure(go.Scatter(x=px.index, y=px, mode="lines", line=dict(color=C["text2"], width=1.2), name="Close"))
    f.add_trace(go.Scatter(x=px.index[fl], y=px[fl], mode="markers", marker=dict(size=7, color=C["neg"]), name="Anomalous day"))
    f.update_layout(height=380, legend=dict(orientation="h", y=1.1))
    T.show(f, "anom")
    top = r["score"].sort_values(ascending=False).head(10).index
    tab = ctx.X_all.loc[top, ["ret_1d", "ret_5d", "vol_20d", "rsi_14", "volume_ratio"]].round(4)
    tab.insert(0, "Anomaly score", r["score"].loc[top].round(3))
    T.section("Ten most unusual days")
    T.table(tab.reset_index().rename(columns={"index": "Date"}))

with t4:
    T.section("How regimes relate to the supervised labels",
              "Share of SELL, HOLD and BUY outcomes in each regime, using the realised labels from the training and test periods.")
    lab = pd.concat([ctx.y_train, ctx.y_test])
    ct = pd.crosstab(reg.reindex(lab.index), lab, normalize="index").reindex(columns=[0, 1, 2], fill_value=0)
    f = go.Figure([go.Bar(x=[f"Regime {i + 1}" for i in ct.index], y=ct[c], name=n, marker_color=col)
                   for c, n, col in [(0, "SELL", C["neg"]), (1, "HOLD", C["text2"]), (2, "BUY", C["pos"])]])
    f.update_layout(barmode="stack", height=360, legend=dict(orientation="h", y=1.1)); f.update_yaxes(tickformat=".0%")
    T.show(f, "ct")
    T.callout("If one regime has a very different BUY or SELL share, the regime carries information about future moves. "
              "If the shares are similar, regimes describe market conditions but do not help predict direction.")
