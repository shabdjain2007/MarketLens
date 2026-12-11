"""MarketLens AI entry point: navigation, global controls and shared state."""
import streamlit as st

st.set_page_config(page_title="MarketLens AI", layout="wide", initial_sidebar_state="expanded")

from core import theme as T          # noqa: E402
from core.data import DataError      # noqa: E402
from core.models import get_context  # noqa: E402

T.inject()

pg = st.navigation({
    "Research": [
        st.Page("views/home.py", title="Overview", default=True),
        st.Page("views/analysis.py", title="Stock analysis"),
        st.Page("views/prediction.py", title="Prediction"),
        st.Page("views/recommendation.py", title="Recommendation"),
    ],
    "Explainable AI": [st.Page("views/lab.py", title="Explainability Lab"),
                       st.Page("views/regime_intel.py", title="Regime intelligence")],
    "Unsupervised learning": [st.Page("views/regimes.py", title="Regimes and anomalies")],
})

SOURCES = {"Yahoo Finance": "yahoo", "Kaggle CSV": "kaggle", "Synthetic (testing only)": "synthetic"}
with st.sidebar:
    st.markdown('<div class="ml-brand">MarketLens <span>AI</span></div>'
                '<div class="ml-brand-sub">Explainable market research</div>', unsafe_allow_html=True)
    st.divider()
    src_label = st.radio("Data source", list(SOURCES), help="Synthetic data is for controlled tests and is labelled on every page.")
    source = SOURCES[src_label]
    upload = None
    if source == "kaggle":
        up = st.file_uploader("Kaggle OHLCV CSV", type="csv")
        upload = (up.getvalue(), up.name) if up else None
        st.caption("Or place the file at data/kaggle/TICKER.csv")
    years = st.slider("History (years)", 3, 15, 8)
    horizon = st.select_slider("Prediction horizon (trading days)", [5, 10, 20], value=5)
    k = st.slider("Signal threshold (x volatility)", 0.2, 1.0, 0.5, 0.1,
                  help="A BUY/SELL label needs a forward return beyond k x trailing volatility x sqrt(horizon).")

left, right = st.columns([3, 2])
left.markdown('<div class="ml-brand-sub" style="padding-top:8px">Ticker search. Examples: AAPL, MSFT, TCS.NS, RELIANCE.NS</div>',
              unsafe_allow_html=True)
ticker = right.text_input("Search ticker", value="AAPL", label_visibility="collapsed",
                          placeholder="Search ticker").strip().upper() or "AAPL"

try:
    ctx = get_context(ticker, source, years, horizon, k, upload[0] if upload else None, upload[1] if upload else None)
except DataError as e:
    st.error(str(e))
    st.stop()
st.session_state["ctx"] = ctx
pg.run()
