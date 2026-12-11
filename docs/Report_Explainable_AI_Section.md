# Explainable Artificial Intelligence in MarketLens AI

## 1. What Explainable AI means
Explainable AI (XAI) is the set of methods that make the behaviour of a Machine Learning model understandable to people. For a stock classifier it answers: which inputs drove this BUY, HOLD or SELL output, in which direction, and how strongly. XAI describes model behaviour. It does not show that the market will move as predicted.

## 2. Why black-box models are hard to interpret
A Random Forest averages hundreds of decision trees, each splitting on different features and thresholds. No single rule or coefficient summarises the result, and interactions between indicators (for example RSI together with volatility) are buried inside the trees. A user cannot tell from the output alone whether the model relied on sensible signals or on noise. Interpretation methods open this box without changing the model.

## 3. SHAP (SHapley Additive exPlanations)
SHAP borrows the Shapley value from cooperative game theory. Each feature is a "player" and the prediction is the "payout". The Shapley value of a feature is its average marginal contribution over all possible orderings of features. Key properties: contributions add up exactly from a base value (the average prediction) to the model output, and a feature that never changes the output gets zero.
MarketLens uses three explainers:
- **TreeExplainer** for the Random Forest: exact and fast, using the tree structure.
- **LinearExplainer** for Logistic Regression: exact, in log-odds units.
- **KernelExplainer**: model-agnostic and approximate; used as a consistency check.
Aggregating local values gives global views: the beeswarm plot, mean |SHAP| bars and dependence plots.

## 4. LIME (Local Interpretable Model-agnostic Explanations)
LIME explains one prediction by creating many perturbed copies of the observation, asking the real model to predict each, weighting the copies by closeness to the original, and fitting a simple linear model to those predictions. The linear weights are the explanation. Its fit quality (R-squared) shows how trustworthy the local approximation is.

## 5. Differences between SHAP and LIME
| | SHAP | LIME |
|---|---|---|
| Foundation | Shapley values, game theory | Local weighted linear surrogate |
| Scope | Local, aggregable to global | Local only |
| Consistency | Additive, contributions sum to the prediction | No guarantee |
| Stability | Deterministic for Tree and Linear | Random sampling, can vary between runs |
| Speed | Fast for trees/linear, slow for Kernel | Moderate |

## 6. Global versus local interpretability
Global interpretability describes the model overall ("RSI and volatility matter most across the test period"). Local interpretability explains one day ("on this date, a low RSI pushed the model towards BUY"). They can disagree: a feature that is unimportant globally may dominate a specific prediction. The Explainability Lab shows both side by side, plus permutation importance (global, model-agnostic) and PDP/ICE (how predictions change as one feature varies).

## 7. Advantages and limitations
**SHAP.** Advantages: theoretical grounding, additivity, global and local views. Limitations: correlated features share credit; Kernel SHAP is slow and depends on the background sample; it explains the model, not causality.
**LIME.** Advantages: works with any model, intuitive. Limitations: instability, sensitivity to kernel width and sampling, perturbations may create unrealistic market states.
**Permutation importance.** Advantage: measured on unseen data. Limitation: correlated features can mask each other.
**PDP/ICE.** Advantage: shows the shape of a feature's effect. Limitation: assumes the feature can vary independently of the others.

## 8. Application to financial predictions
Features are technical indicators (returns, moving-average gaps, RSI, MACD histogram, Bollinger %B, volatility, ATR, volume ratio). Labels come from the forward return compared with a volatility-scaled threshold. Models are trained on earlier data and tested on later data, with a gap to prevent overlap. Explanations are produced for the real fitted pipelines and real observations. Financial returns are noisy, so out-of-sample accuracy may be close to chance, and the application reports this openly with a majority-class baseline. A convincing explanation of a weak model remains an explanation of a weak model.

## 9. Responsible interpretation
- SHAP and LIME never prove that a price will rise or fall.
- Authentic (Yahoo Finance, Kaggle) and synthetic results are labelled separately and never mixed.
- No accuracy, prediction, SHAP value or LIME weight is hard-coded or invented.
