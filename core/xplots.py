"""Plotly figures for explainability. All inputs are real SHAP/LIME/model outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .theme import C


def beeswarm(values: np.ndarray, X: pd.DataFrame, cls: int, unit: str, top: int = 12) -> go.Figure:
    sv = values[:, :, cls]
    order = np.argsort(-np.abs(sv).mean(0))[:top][::-1]       # most important ends up on top
    rng = np.random.default_rng(0)
    xs, ys, cs, raw = [], [], [], []
    for pos, j in enumerate(order):
        col = X.iloc[:, j].to_numpy(float)
        lo, hi = np.nanpercentile(col, [5, 95])
        xs.append(sv[:, j]); raw.append(col)
        cs.append(np.clip((col - lo) / (hi - lo + 1e-12), 0, 1))
        ys.append(pos + rng.uniform(-0.28, 0.28, len(col)))
    names = [X.columns[j] for j in order]
    fig = go.Figure(go.Scatter(
        x=np.concatenate(xs), y=np.concatenate(ys), mode="markers",
        marker=dict(size=5, opacity=0.75, color=np.concatenate(cs), colorscale=[[0, C["accent"]], [1, C["gold"]]],
                    colorbar=dict(title=dict(text="Feature value"), tickvals=[0, 1], ticktext=["Low", "High"],
                                  thickness=10, len=0.6, outlinewidth=0)),
        customdata=np.concatenate(raw), hovertemplate="SHAP %{x:+.4f}<br>value %{customdata:.4g}<extra></extra>"))
    fig.add_vline(x=0, line_color=C["border"])
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=names, showgrid=False)
    fig.update_xaxes(title=f"SHAP value ({unit})")
    fig.update_layout(title="Beeswarm: every test observation, one dot per feature", height=460)
    return fig


def mean_abs_bar(values: np.ndarray, features: list, cls: int, unit: str) -> go.Figure:
    s = pd.Series(np.abs(values[:, :, cls]).mean(0), index=features).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=C["accent"],
                           hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title=f"Mean |SHAP| ({unit})")
    fig.update_layout(title="Global importance", height=460)
    return fig


def pos_neg_bar(values: np.ndarray, features: list, cls: int) -> go.Figure:
    sv = values[:, :, cls]
    pos, neg = np.clip(sv, 0, None).mean(0), np.clip(sv, None, 0).mean(0)
    order = np.argsort(np.abs(pos) + np.abs(neg))
    f = [features[i] for i in order]
    fig = go.Figure([go.Bar(x=pos[order], y=f, orientation="h", name="Pushes towards class", marker_color=C["pos"]),
                     go.Bar(x=neg[order], y=f, orientation="h", name="Pushes away from class", marker_color=C["neg"])])
    fig.update_layout(barmode="relative", title="Average positive and negative contribution", height=460,
                      legend=dict(orientation="h", y=1.08))
    return fig


def dependence(X: pd.DataFrame, values: np.ndarray, cls: int, feature: str, color_by: str | None, unit: str) -> go.Figure:
    j = list(X.columns).index(feature)
    marker = dict(size=6, opacity=0.8, color=C["accent"])
    if color_by:
        marker = dict(size=6, opacity=0.8, color=X[color_by], colorscale=[[0, C["accent"]], [1, C["gold"]]],
                      colorbar=dict(title=dict(text=color_by), thickness=10, outlinewidth=0))
    fig = go.Figure(go.Scatter(x=X[feature], y=values[:, j, cls], mode="markers", marker=marker,
                               hovertemplate=f"{feature} %{{x:.4g}}<br>SHAP %{{y:+.4f}}<extra></extra>"))
    fig.add_hline(y=0, line_color=C["border"])
    fig.update_layout(title=f"Dependence: {feature}", height=420)
    fig.update_xaxes(title=feature); fig.update_yaxes(title=f"SHAP value ({unit})")
    return fig


def waterfall(shap_s: pd.Series, x: pd.Series, base: float, output: float, unit: str, top: int = 8) -> go.Figure:
    s = shap_s.reindex(shap_s.abs().sort_values(ascending=False).index)
    head, rest = s.iloc[:top], s.iloc[top:]
    labels = ["Base value"] + [f"{n} = {x[n]:.3g}" for n in head.index]
    vals = [base] + list(head.values)
    meas = ["absolute"] + ["relative"] * len(head)
    if len(rest):
        labels.append(f"Other {len(rest)} features"); vals.append(float(rest.sum())); meas.append("relative")
    labels.append("Model output"); vals.append(output); meas.append("total")
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=vals, measure=meas, text=[f"{v:+.3f}" if m == "relative" else f"{v:.3f}" for v, m in zip(vals, meas)],
        textposition="outside", connector=dict(line=dict(color=C["border"])),
        increasing=dict(marker=dict(color=C["pos"])), decreasing=dict(marker=dict(color=C["neg"])),
        totals=dict(marker=dict(color=C["accent"]))))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=f"Model output ({unit})")
    fig.update_layout(title="Waterfall: from the base value to this prediction", height=440, showlegend=False)
    return fig


def signed_bar(s: pd.Series, title: str, axis_title: str, top: int = 12) -> go.Figure:
    s = s.reindex(s.abs().sort_values(ascending=False).index).iloc[:top][::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[C["pos"] if v > 0 else C["neg"] for v in s.values],
                           hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
    fig.add_vline(x=0, line_color=C["border"])
    fig.update_xaxes(title=axis_title)
    fig.update_layout(title=title, height=420)
    return fig


def compare_bar(shap_s: pd.Series, lime_s: pd.Series, top: int = 10) -> go.Figure:
    order = shap_s.abs().sort_values(ascending=False).index[:top][::-1]
    fig = go.Figure([go.Bar(x=shap_s[order], y=order, orientation="h", name="SHAP", marker_color=C["accent"]),
                     go.Bar(x=lime_s.reindex(order), y=order, orientation="h", name="LIME", marker_color=C["gold"])])
    fig.add_vline(x=0, line_color=C["border"])
    fig.update_layout(barmode="group", title="Same observation, same class: SHAP and LIME contributions", height=480,
                      legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title="Contribution (SHAP and LIME scales are not identical)")
    return fig


def perm_bar(df: pd.DataFrame) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["mean"], y=d["feature"], orientation="h", marker_color=C["accent"],
                           error_x=dict(type="data", array=d["std"], color=C["text2"], thickness=1)))
    fig.add_vline(x=0, line_color=C["border"])
    fig.update_xaxes(title="Drop in balanced accuracy when the feature is shuffled")
    fig.update_layout(title="Permutation importance (test set)", height=440)
    return fig


def ice_plot(res: dict, feature: str, cls_name: str) -> go.Figure:
    fig = go.Figure()
    for row in res["ice"]:
        fig.add_trace(go.Scatter(x=res["grid"], y=row, mode="lines", line=dict(color=C["text2"], width=1),
                                 opacity=0.18, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=res["grid"], y=res["pdp"], mode="lines", name="PDP (average)", line=dict(color=C["accent"], width=3)))
    fig.add_trace(go.Scatter(x=res["grid"], y=res["obs"], mode="lines", name="Selected observation (ICE)", line=dict(color=C["gold"], width=2.5, dash="dash")))
    fig.add_vline(x=res["obs_value"], line_color=C["gold"], line_dash="dot")
    fig.update_xaxes(title=feature); fig.update_yaxes(title=f"P({cls_name})")
    fig.update_layout(title=f"ICE curves and PDP for {feature}", height=460, legend=dict(orientation="h", y=1.08))
    return fig
