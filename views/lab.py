import numpy as np
import pandas as pd
import streamlit as st

from core import explain as E
from core import theme as T
from core import xplots as P
from core.features import DESCRIPTIONS

ctx = st.session_state["ctx"]
T.page_header("Explainability Lab",
              f"Why the {ctx.horizon}-day BUY / HOLD / SELL model behaves as it does for {ctx.ticker}. "
              "Every number below is computed from the trained model, the real observation and the real preprocessing pipeline.", ctx.ds)

# ------------------------------------------------------------------ controls
c1, c2, c3, c4 = st.columns([1.2, 1.6, 1.2, 1])
model_name = c1.selectbox("Model", list(ctx.pipes))
latest_label = f"Latest ({ctx.X_all.index[-1].date()}, outcome unknown)"
obs_sel = c2.selectbox("Observation", [latest_label] + [str(d.date()) for d in ctx.X_test.index[::-1]])
method = c3.selectbox("Local SHAP explainer", E.available_methods(model_name))
pipe = ctx.pipes[model_name]
if obs_sel == latest_label:
    x, actual = ctx.X_all.iloc[[-1]], None
else:
    ts = pd.Timestamp(obs_sel)
    x, actual = ctx.X_test.loc[[ts]], (int(ctx.y_test.loc[ts]), float(ctx.r_test.loc[ts]))
probs = pipe.predict_proba(x)[0]
pred_cls = int(np.argmax(probs))
cls_name = c4.selectbox("Class explained", E.CLASSES, index=pred_cls)
cls = E.CLASSES.index(cls_name)
xs = x.iloc[0]

T.tiles([("Observation date", str(x.index[0].date())),
         ("Model prediction", E.CLASSES[pred_cls], f"P = {probs[pred_cls]:.1%}", None),
         ("P(SELL)  P(HOLD)  P(BUY)", "  ".join(f"{p:.0%}" for p in probs)),
         ("Realised outcome", E.CLASSES[actual[0]] if actual else "Not yet known",
          f"{ctx.horizon}-day return {actual[1]:+.2%}" if actual else "forward return pending", None)])

with st.spinner("Computing SHAP and LIME for this observation"):
    sg = E.shap_global(ctx, model_name)
    loc = E.shap_local(ctx, model_name, method, x, cls)
    lime = E.lime_local(ctx, model_name, x, cls)
cmp_ = E.compare_attributions(loc["values"], lime["weights"])
unit = loc["unit"]

tabs = st.tabs(["SHAP global", "SHAP individual", "LIME individual", "SHAP vs LIME",
                "Feature importance", "PDP and ICE", "Recommendation explained"])

# ------------------------------------------------------------------ SHAP global
with tabs[0]:
    T.section("Global interpretation with SHAP",
              f"{sg['method']} on the {len(ctx.X_test)} test observations. Values are in {sg['unit']} units for class {cls_name}.")
    a, b = st.columns(2)
    with a:
        T.show(P.beeswarm(sg["values"], sg["X"], cls, sg["unit"]), "bee")
    with b:
        T.show(P.mean_abs_bar(sg["values"], ctx.features, cls, sg["unit"]), "meanabs")
    st.caption("Beeswarm: each dot is one day. Horizontal position is how much the feature pushed the model towards (right) or away from (left) the class. "
               "Colour shows whether the feature value was low or high that day.")
    a, b = st.columns(2)
    with a:
        T.show(P.pos_neg_bar(sg["values"], ctx.features, cls), "posneg")
    with b:
        top_feat = int(np.argmax(np.abs(sg["values"][:, :, cls]).mean(0)))
        feat = st.selectbox("Dependence feature", ctx.features, index=top_feat)
        others = [None] + [f for f in ctx.features if f != feat]
        auto = ctx.X_test.corr()[feat].drop(feat).abs().idxmax()
        color_by = st.selectbox("Colour by", others, index=others.index(auto))
        T.show(P.dependence(sg["X"], sg["values"], cls, feat, color_by, sg["unit"]), "dep")

# ------------------------------------------------------------------ SHAP individual
with tabs[1]:
    T.section("Individual explanation with SHAP",
              f"{loc['method']} for {x.index[0].date()}, class {cls_name}. Base value plus feature contributions gives the model output.")
    a, b = st.columns([3, 2])
    with a:
        T.show(P.waterfall(loc["values"], xs, loc["base"], loc["output"], loc["unit"]), "wf")
    with b:
        t = pd.DataFrame({"Feature": loc["values"].index, "Value": xs.values.round(4), "SHAP": loc["values"].values.round(4),
                          "Direction": np.where(loc["values"].values > 0, "Supports", "Opposes")})
        t = t.reindex(t["SHAP"].abs().sort_values(ascending=False).index)
        T.table(t)
    st.caption(f"Additivity check: base {loc['base']:.4f} + sum of contributions {loc['values'].sum():+.4f} versus model output {loc['output']:.4f} "
               f"(gap {loc['gap']:+.4f}). Gap is near zero when the explainer is exact for this model.")

# ------------------------------------------------------------------ LIME
with tabs[2]:
    T.section("Individual explanation with LIME",
              "LimeTabularExplainer perturbs this observation, asks the real pipeline for predictions, and fits a weighted linear surrogate nearby.")
    a, b = st.columns([3, 2])
    with a:
        T.show(P.signed_bar(lime["weights"], f"LIME weights for P({cls_name})", "Local surrogate weight"), "limebar")
    with b:
        lt = lime["table"].copy()
        lt["weight"] = lt["weight"].round(4)
        lt["Direction"] = np.where(lt["weight"] > 0, "Supports", "Opposes")
        T.table(lt.rename(columns={"feature": "Feature", "rule": "Rule used by LIME", "weight": "Weight"}))
    T.tiles([("Model P(" + cls_name + ")", f"{lime['model_prob']:.3f}"), ("Surrogate prediction", f"{lime['local_pred']:.3f}"),
             ("Surrogate fit (R-squared)", f"{lime['r2']:.3f}")])
    T.callout("LIME explains a simplified local model. A low surrogate R-squared means the linear approximation is poor "
              "and the explanation should be trusted less. LIME is also random: a different seed can change small weights.")

# ------------------------------------------------------------------ comparison
with tabs[3]:
    T.section("SHAP versus LIME on the same prediction", f"{model_name}, {x.index[0].date()}, class {cls_name}.")
    T.show(P.compare_bar(loc["values"], lime["weights"]), "cmp")
    T.tiles([("Rank correlation of |contribution|", f"{cmp_['rank_corr']:.2f}"),
             (f"Top-{cmp_['k']} feature overlap", f"{cmp_['overlap']:.0%}"),
             ("Sign agreement (top features)", f"{cmp_['sign_agreement']:.0%}")])
    verdict = ("The two methods broadly agree on which features matter and in which direction."
               if cmp_["sign_agreement"] >= 0.8 and cmp_["overlap"] >= 0.6 else
               "The methods only partly agree. Treat the shared features as the more reliable findings and the rest as uncertain.")
    T.callout(verdict, "ok" if "broadly" in verdict else "")
    if method != "KernelExplainer" and st.checkbox("Also run model-agnostic Kernel SHAP as a consistency check"):
        with st.spinner("Running KernelExplainer"):
            k = E.shap_local(ctx, model_name, "KernelExplainer", x, cls)
        rho = np.corrcoef(k["values"], loc["values"])[0, 1]
        T.callout(f"Kernel SHAP and {method} contributions correlate at {rho:.2f} for this observation. "
                  "Differences come from the background sample and the different output scale." if method == "LinearExplainer"
                  else f"Kernel SHAP and TreeExplainer contributions correlate at {rho:.2f}. Both estimate the same Shapley values, "
                       "so close agreement is expected.")
    with st.expander("Conceptual comparison for the viva"):
        T.table(pd.DataFrame({
            "": ["Idea", "Scope", "Guarantees", "Cost", "Main weakness"],
            "SHAP": ["Shapley values from game theory: fair share of the prediction per feature", "Local, aggregated into global",
                     "Contributions add up to the prediction (additivity)", "Fast for trees and linear models, slow for Kernel",
                     "Correlated features share credit; explains the model, not causes"],
            "LIME": ["Local linear surrogate fitted to perturbed samples", "Local only",
                     "None: depends on kernel width and sampling", "Moderate, needs many model calls",
                     "Unstable across runs; perturbations may be unrealistic"]}))

# ------------------------------------------------------------------ importance
with tabs[4]:
    T.section("Feature importance", "Permutation importance is model-agnostic and measured on unseen test data. SHAP importance is computed from the model internals.")
    a, b = st.columns(2)
    pi = E.perm_importance(ctx, model_name)
    with a:
        T.show(P.perm_bar(pi), "perm")
    with b:
        gi = pd.Series(np.abs(sg["values"][:, :, cls]).mean(0), index=ctx.features)
        li = loc["values"].abs()
        comp = pd.DataFrame({"Feature": ctx.features,
                             "Global SHAP rank": gi.rank(ascending=False).astype(int).values,
                             "Permutation rank": pi.set_index("feature")["mean"].rank(ascending=False).reindex(ctx.features).astype(int).values,
                             "Local SHAP rank (this day)": li.rank(ascending=False).astype(int).values}).sort_values("Global SHAP rank")
        T.table(comp)
        st.caption("Global versus local: a feature that is important on average may be irrelevant for one day, and the reverse.")
    T.callout("Permutation importance near zero or negative means shuffling the feature did not hurt test accuracy, so the model does not rely on it out of sample.")
    with st.expander("Feature glossary"):
        T.table(pd.DataFrame({"Feature": list(DESCRIPTIONS), "Meaning": list(DESCRIPTIONS.values())}))

# ------------------------------------------------------------------ PDP / ICE
with tabs[5]:
    T.section("Partial dependence and individual conditional expectation",
              "One feature is varied across its 5th to 95th percentile while the others stay as observed. Thin lines are individual days (ICE), the teal line is their average (PDP), the dashed line is the selected observation.")
    top5 = list(pi["feature"].head(1))[0]
    feat2 = st.selectbox("Feature", ctx.features, index=ctx.features.index(top5), key="pdpfeat")
    T.show(P.ice_plot(E.pdp_ice(ctx, model_name, feat2, cls, x), feat2, cls_name), "ice")

# ------------------------------------------------------------------ rationale
with tabs[6]:
    T.section("Why this recommendation", "Plain-language summary generated from the numbers above.")
    s = loc["values"]
    pos, neg = s[s > 0].nlargest(3), s[s < 0].nsmallest(3)
    fmt = lambda ser: "; ".join(f"{n} = {xs[n]:.3g} ({v:+.3f})" for n, v in ser.items()) or "none"
    margin = np.sort(probs)[-1] - np.sort(probs)[-2]
    bal = ctx.metrics.set_index("Model").loc[model_name, "Balanced accuracy"]
    st.markdown(f"""
**Prediction.** On {x.index[0].date()} the {model_name} gives {E.CLASSES[pred_cls]} the highest probability ({probs[pred_cls]:.1%}). The class explained here is {cls_name}.

**What supported {cls_name}.** {fmt(pos)}.

**What opposed {cls_name}.** {fmt(neg)}.

**SHAP.** Contributions are Shapley values from {loc['method']}, in {unit} units, and add up from a base value of {loc['base']:.3f} to the model output of {loc['output']:.3f}.

**LIME.** The local surrogate ranks {lime['weights'].abs().idxmax()} as the most influential feature (weight {lime['weights'][lime['weights'].abs().idxmax()]:+.3f}). Its fit to the model nearby has R-squared {lime['r2']:.2f}.

**Do the methods agree?** Top-{cmp_['k']} overlap {cmp_['overlap']:.0%}, sign agreement {cmp_['sign_agreement']:.0%}, rank correlation {cmp_['rank_corr']:.2f}.
""")
    T.section("Uncertainty and limitations")
    st.markdown(f"""
- The gap between the top two class probabilities is {margin:.1%}. A small gap means the model is close to indifferent.
- Out-of-sample balanced accuracy of this model is {bal:.1%}; chance level for three classes is about 33%.
- SHAP and LIME describe how the model behaves. They do not show that the price will rise or fall.
- Correlated indicators (for example the 5-day and 10-day returns) share credit, so individual contributions can shift between them.
- Results depend on the data source ({ctx.ds.label}), the horizon and the label threshold chosen in the sidebar.
""")
