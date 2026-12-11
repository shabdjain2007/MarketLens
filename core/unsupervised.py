"""Unsupervised analysis of the same 12 features: PCA, K-Means regimes, Isolation Forest anomalies.

Descriptive only: nothing here feeds the supervised BUY/HOLD/SELL models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .models import Context

SEED = 42


def _scaled(ctx: Context):
    if "Z" not in ctx.memo:
        sc = StandardScaler().fit(ctx.X_all)
        ctx.memo["Z"] = sc.transform(ctx.X_all)
    return ctx.memo["Z"]


def silhouette_sweep(ctx: Context, ks=range(2, 7)) -> pd.DataFrame:
    if "sil" not in ctx.memo:
        Z = _scaled(ctx)
        ctx.memo["sil"] = pd.DataFrame({"k": list(ks), "silhouette": [
            silhouette_score(Z, KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)) for k in ks]})
    return ctx.memo["sil"]


def run(ctx: Context, k: int, contamination: float) -> dict:
    key = ("unsup", k, contamination)
    if key in ctx.memo:
        return ctx.memo[key]
    Z, X = _scaled(ctx), ctx.X_all
    pca = PCA(n_components=min(6, Z.shape[1]), random_state=SEED).fit(Z)
    P = pca.transform(Z)
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    # renumber regimes by average volatility so Regime 1 is always the calmest
    order = pd.Series(X["vol_20d"].values).groupby(km.labels_).mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    reg = pd.Series([remap[v] for v in km.labels_], index=X.index, name="regime")
    prof = X.groupby(reg).mean()
    prof.insert(0, "share", reg.value_counts(normalize=True).sort_index())
    vol_med = X["vol_20d"].median()
    names = {}
    for r, row in prof.iterrows():
        v = "High volatility" if row["vol_20d"] > vol_med else "Low volatility"
        t = "rising" if row["ret_20d"] > 0 else "falling"
        names[r] = f"Regime {r + 1}: {v}, {t}"
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(Z)
    score = pd.Series(-iso.score_samples(Z), index=X.index, name="anomaly_score")
    flag = pd.Series(iso.predict(Z) == -1, index=X.index, name="anomaly")
    res = dict(pca=pca, P=pd.DataFrame(P[:, :2], index=X.index, columns=["PC1", "PC2"]),
               loadings=pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"]),
               regime=reg, profile=prof, names=names, silhouette=float(silhouette_score(Z, reg.values)),
               score=score, flag=flag)
    ctx.memo[key] = res
    return res


# ====================================================================================
# Regime intelligence: unsupervised structure used to judge and explain the supervised model.
# Clustering and anomaly models are fitted on TRAINING features only, then applied to
# the test period, so no future information leaks into the experiment.
# ====================================================================================
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from .models import _pipe, best_model  # noqa: E402


def train_regimes(ctx: Context, k: int, contamination: float = 0.05) -> dict:
    key = ("trreg", k, contamination)
    if key in ctx.memo:
        return ctx.memo[key]
    sc = StandardScaler().fit(ctx.X_train)
    Ztr = sc.transform(ctx.X_train)
    km = KMeans(k, n_init=10, random_state=SEED).fit(Ztr)
    order = list(pd.Series(ctx.X_train["vol_20d"].values).groupby(km.labels_).mean().sort_values().index)
    remap = {old: new for new, old in enumerate(order)}
    centers = km.cluster_centers_[order]                      # row i = regime i (calmest first)
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(Ztr)
    reg_tr = pd.Series([remap[v] for v in km.labels_], index=ctx.X_train.index)
    prof = ctx.X_train.groupby(reg_tr).mean()
    med = ctx.X_train["vol_20d"].median()
    names = {r: f"Regime {r + 1}: {'high' if row['vol_20d'] > med else 'low'} volatility, "
                f"{'rising' if row['ret_20d'] > 0 else 'falling'}" for r, row in prof.iterrows()}

    def assign(X: pd.DataFrame) -> np.ndarray:
        return np.array([remap[v] for v in km.predict(sc.transform(X))])

    res = dict(scaler=sc, centers=centers, iso=iso, assign=assign, names=names, k=k)
    ctx.memo[key] = res
    return res


def experiment(ctx: Context, k: int) -> dict:
    """(1) Does adding the regime as a feature help? (2) Where is the best model reliable?"""
    key = ("exp", k)
    if key in ctx.memo:
        return ctx.memo[key]
    R = train_regimes(ctx, k)
    reg_tr, reg_te = R["assign"](ctx.X_train), R["assign"](ctx.X_test)

    def with_regime(X: pd.DataFrame, reg: np.ndarray) -> pd.DataFrame:
        X = X.copy()
        for g in range(k):
            X[f"regime_{g + 1}"] = (reg == g).astype(float)
        return X

    rf = _pipe(RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                      class_weight="balanced_subsample", random_state=SEED, n_jobs=-1))
    rf.fit(with_regime(ctx.X_train, reg_tr), ctx.y_train)
    bal_with = balanced_accuracy_score(ctx.y_test, rf.predict(with_regime(ctx.X_test, reg_te)))
    bal_without = float(ctx.metrics.set_index("Model").loc["Random Forest", "Balanced accuracy"])

    bm = best_model(ctx)
    pred = ctx.pipes[bm].predict(ctx.X_test)
    ok = pd.Series(pred == ctx.y_test.values, index=ctx.X_test.index)
    rows = []
    for g in range(k):
        m = reg_te == g
        if m.sum() == 0:
            rows.append(dict(regime=R["names"][g], days=0, accuracy=np.nan, baseline=np.nan)); continue
        rows.append(dict(regime=R["names"][g], days=int(m.sum()), accuracy=float(ok[m].mean()),
                         baseline=float(ctx.y_test[m].value_counts(normalize=True).max())))
    flag = R["iso"].predict(R["scaler"].transform(ctx.X_test)) == -1
    anom = dict(n_anom=int(flag.sum()), acc_anom=float(ok[flag].mean()) if flag.any() else np.nan,
                acc_norm=float(ok[~flag].mean()))
    res = dict(bal_with=float(bal_with), bal_without=bal_without, per_regime=pd.DataFrame(rows), anom=anom, best=bm)
    ctx.memo[key] = res
    return res


def explain_day(ctx: Context, k: int, x: pd.DataFrame) -> dict:
    """Why is this day in its regime, and is it unusual?  Both answers are exact decompositions."""
    R = train_regimes(ctx, k)
    z = R["scaler"].transform(x)[0]
    d2 = ((R["centers"] - z) ** 2).sum(axis=1)
    a, b = np.argsort(d2)[:2]
    # feature-wise reduction in squared distance from choosing regime a over the runner-up b
    contrib = pd.Series((z - R["centers"][b]) ** 2 - (z - R["centers"][a]) ** 2, index=ctx.features)
    score = float(-R["iso"].score_samples(R["scaler"].transform(x))[0])
    flag = bool(R["iso"].predict(R["scaler"].transform(x))[0] == -1)
    return dict(regime=int(a), runner_up=int(b), contrib=contrib, advantage=float(d2[b] - d2[a]),
                z=pd.Series(z, index=ctx.features), anomaly=flag, score=score, names=R["names"])
