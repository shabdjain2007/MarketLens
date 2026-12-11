"""Explainability engine. Everything is computed from the trained pipelines and the real observation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from .models import CLASS_NAMES, Context

CLASSES = ["SELL", "HOLD", "BUY"]


def _as_3d(sv, n_classes: int = 3) -> np.ndarray:
    """Normalise SHAP output (list of arrays or ndarray) to shape (samples, features, classes)."""
    if isinstance(sv, list):
        sv = np.stack([np.asarray(s) for s in sv], axis=-1)
    sv = np.asarray(sv)
    return sv[..., None] if sv.ndim == 2 else sv


def is_forest(ctx: Context, model_name: str) -> bool:
    return isinstance(ctx.pipes[model_name].named_steps["model"], RandomForestClassifier)


def available_methods(model_name: str) -> list[str]:
    return ["TreeExplainer", "KernelExplainer"] if model_name == "Random Forest" else ["LinearExplainer", "KernelExplainer"]


def _fn(ctx: Context, model_name: str):
    pipe, cols = ctx.pipes[model_name], list(ctx.features)
    return lambda a: pipe.predict_proba(pd.DataFrame(a, columns=cols))


def _explainer(ctx: Context, model_name: str, method: str):
    key = ("expl", model_name, method)
    if key not in ctx.memo:
        pipe = ctx.pipes[model_name]
        sc, mdl = pipe.named_steps["scaler"], pipe.named_steps["model"]
        if method == "TreeExplainer":
            ctx.memo[key] = shap.TreeExplainer(mdl)
        elif method == "LinearExplainer":
            ctx.memo[key] = shap.LinearExplainer(mdl, sc.transform(ctx.X_train))
        else:
            ctx.memo[key] = shap.KernelExplainer(_fn(ctx, model_name), shap.kmeans(ctx.X_train, 10))
    return ctx.memo[key]


# ------------------------------------------------------------------ SHAP
def shap_global(ctx: Context, model_name: str) -> dict:
    key = ("sg", model_name)
    if key not in ctx.memo:
        method = "TreeExplainer" if is_forest(ctx, model_name) else "LinearExplainer"
        e = _explainer(ctx, model_name, method)
        Xs = ctx.pipes[model_name].named_steps["scaler"].transform(ctx.X_test)
        sv = e.shap_values(Xs, check_additivity=False) if method == "TreeExplainer" else e.shap_values(Xs)
        ctx.memo[key] = dict(values=_as_3d(sv), X=ctx.X_test, method=method,
                             unit="probability" if method == "TreeExplainer" else "log-odds")
    return ctx.memo[key]


def shap_local(ctx: Context, model_name: str, method: str, x: pd.DataFrame, cls: int) -> dict:
    key = ("sl", model_name, method, x.index[0], cls)
    if key in ctx.memo:
        return ctx.memo[key]
    pipe = ctx.pipes[model_name]
    e = _explainer(ctx, model_name, method)
    if method == "KernelExplainer":
        sv = e.shap_values(x.values, nsamples=300, silent=True)
        output, unit = float(pipe.predict_proba(x)[0, cls]), "probability"
    else:
        xs = pipe.named_steps["scaler"].transform(x)
        if method == "TreeExplainer":
            sv = e.shap_values(xs, check_additivity=False)
            output, unit = float(pipe.predict_proba(x)[0, cls]), "probability"
        else:
            sv = e.shap_values(xs)
            output, unit = float(pipe.decision_function(x)[0, cls]), "log-odds"
    vals = _as_3d(sv)[0, :, cls]
    base = float(np.atleast_1d(e.expected_value)[cls])
    res = dict(values=pd.Series(vals, index=ctx.features), base=base, output=output, unit=unit,
               gap=float(base + vals.sum() - output), method=method)
    ctx.memo[key] = res
    return res


# ------------------------------------------------------------------ LIME
def lime_local(ctx: Context, model_name: str, x: pd.DataFrame, cls: int, num_samples: int = 3000) -> dict:
    key = ("lime", model_name, x.index[0], cls, num_samples)
    if key in ctx.memo:
        return ctx.memo[key]
    ekey = ("limeexp",)
    if ekey not in ctx.memo:
        ctx.memo[ekey] = LimeTabularExplainer(
            ctx.X_train.values, feature_names=list(ctx.features), class_names=CLASSES,
            mode="classification", discretize_continuous=True, random_state=7)
    exp = ctx.memo[ekey].explain_instance(x.values.ravel(), _fn(ctx, model_name),
                                          num_features=len(ctx.features), labels=(cls,), num_samples=num_samples)
    pairs = exp.local_exp[cls]                      # [(feature index, weight)] sorted by |weight|
    rules = [r for r, _ in exp.as_list(label=cls)]  # same order, with discretised rule text
    df = pd.DataFrame({"feature": [ctx.features[i] for i, _ in pairs], "rule": rules,
                       "weight": [w for _, w in pairs]})
    res = dict(table=df, weights=df.set_index("feature")["weight"], intercept=float(exp.intercept[cls]),
               local_pred=float(np.atleast_1d(exp.local_pred)[0]),
               r2=float(getattr(exp, "score", np.nan)),
               model_prob=float(ctx.pipes[model_name].predict_proba(x)[0, cls]))
    ctx.memo[key] = res
    return res


def compare_attributions(shap_s: pd.Series, lime_s: pd.Series, k: int = 5) -> dict:
    both = pd.concat([shap_s.rename("shap"), lime_s.rename("lime")], axis=1).dropna()
    rho = spearmanr(both["shap"].abs(), both["lime"].abs())[0]
    top_s, top_l = set(shap_s.abs().nlargest(k).index), set(lime_s.abs().nlargest(k).index)
    union = list(top_s | top_l)
    sign = float((np.sign(both.loc[union, "shap"]) == np.sign(both.loc[union, "lime"])).mean())
    return dict(rank_corr=float(rho), overlap=len(top_s & top_l) / k, sign_agreement=sign, k=k)


# ------------------------------------------------------------------ global model-agnostic
def perm_importance(ctx: Context, model_name: str, n_repeats: int = 15) -> pd.DataFrame:
    key = ("perm", model_name)
    if key not in ctx.memo:
        r = permutation_importance(ctx.pipes[model_name], ctx.X_test, ctx.y_test,
                                   scoring="balanced_accuracy", n_repeats=n_repeats, random_state=0)
        ctx.memo[key] = pd.DataFrame({"feature": ctx.features, "mean": r.importances_mean,
                                      "std": r.importances_std}).sort_values("mean", ascending=False)
    return ctx.memo[key]


def pdp_ice(ctx: Context, model_name: str, feature: str, cls: int, x: pd.DataFrame,
            n_grid: int = 25, n_ice: int = 60) -> dict:
    """Manual PDP/ICE: vary one feature over its 5th-95th percentile range, predict with the real pipeline."""
    pipe = ctx.pipes[model_name]
    X = ctx.X_test
    sample = X.sample(min(n_ice, len(X)), random_state=0)
    grid = np.linspace(X[feature].quantile(0.05), X[feature].quantile(0.95), n_grid)

    def curves(frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), n_grid))
        for j, g in enumerate(grid):
            tmp = frame.copy()
            tmp[feature] = g
            out[:, j] = pipe.predict_proba(tmp)[:, cls]
        return out

    ice = curves(sample)
    return dict(grid=grid, ice=ice, pdp=ice.mean(0), obs=curves(x)[0], obs_value=float(x[feature].iloc[0]))
