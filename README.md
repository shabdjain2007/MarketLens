# MarketLens AI

Explainable stock-signal research workspace built with Streamlit, scikit-learn, SHAP and LIME.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Data
- **Yahoo Finance** (default): needs internet. Enter a ticker in the top bar.
- **Kaggle CSV**: download an OHLCV file (columns Date, Open, High, Low, Close, Volume), then upload it in the sidebar or save it as `data/kaggle/TICKER.csv`.
- **Synthetic**: random-walk data for testing only. Every page shows a red "Synthetic data" badge. Expect chance-level accuracy.

## Structure
- `app.py` navigation, sidebar controls, ticker search
- `core/theme.py` palette, CSS, Plotly template, reusable components
- `core/data.py` data sources and labelling
- `core/features.py` indicators, features, labels
- `core/models.py` training, time-ordered split with purge gap, metrics
- `core/explain.py` SHAP (Tree, Linear, Kernel), LIME, permutation importance, PDP/ICE
- `core/xplots.py` explainability charts
- `views/` Overview, Stock analysis, Prediction, Recommendation, Explainability Lab
- `docs/Report_Explainable_AI_Section.md` report section on XAI

## Viva notes
- Why a time split? Shuffling would leak future information into training.
- Why a baseline? Accuracy below the majority-class rate means no real skill.
- SHAP explains the model, not the market.
