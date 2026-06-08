"""
app/dashboard.py
-----------------
Streamlit dashboard for AQI predictions.

Run with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import AQI_CATEGORIES, CITY_NAME, HAZARDOUS_THRESHOLD
from src.utils.alerts import get_aqi_category

# ── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=f"AQI Predictor — {CITY_NAME}",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-title { font-size: 2.5rem; font-weight: 800; margin-bottom: 0; }
    .subtitle   { color: #888; margin-top: 0; font-size: 1.1rem; }
    .aqi-card   {
        border-radius: 12px; padding: 1.2rem 1.5rem;
        text-align: center; margin: 0.25rem;
    }
    .aqi-value  { font-size: 3rem; font-weight: 900; line-height: 1; }
    .aqi-label  { font-size: 0.9rem; margin-top: 0.3rem; opacity: 0.85; }
    .alert-box  {
        background: #fff3cd; border-left: 5px solid #ffc107;
        padding: 0.8rem 1rem; border-radius: 6px; margin: 0.5rem 0;
    }
    .info-box   {
        background: #e8f4fd; border-left: 5px solid #2196F3;
        padding: 0.8rem 1rem; border-radius: 6px; margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper functions ─────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)  # refresh every hour
def get_predictions():
    """Cached predictions — refreshes every hour."""
    try:
        from src.inference.predict import predict_next_3_days
        return predict_next_3_days()
    except Exception as exc:
        st.warning(f"Live inference failed: {exc}. Using demo data.")
        return _demo_predictions()


def _demo_predictions():
    """Fallback demo data when APIs are not configured."""
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    days = {}
    for i, aqi in enumerate([112, 95, 78], 1):
        d = (now + timedelta(days=i)).strftime("%Y-%m-%d")
        days[f"Day {i} ({d})"] = aqi
    return {
        "predictions":        days,
        "alerts":             [],
        "current_aqi":        103.0,
        "feature_importance": {
            "pm25": 0.32, "pm10": 0.18, "wind_speed": 0.12,
            "humidity": 0.10, "temperature": 0.08, "aqi_lag_1h": 0.07,
            "aqi_lag_24h": 0.06, "hour": 0.04, "pressure": 0.02, "o3": 0.01,
        },
        "last_updated": now.isoformat(),
    }


def aqi_gauge(aqi: float, title: str = "Current AQI") -> go.Figure:
    """Plotly gauge chart for a single AQI value."""
    category, colour = get_aqi_category(aqi)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=aqi,
        title={"text": title, "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 300], "tickwidth": 1},
            "bar":  {"color": colour},
            "steps": [
                {"range": [0,   50],  "color": "#00e400"},
                {"range": [51,  100], "color": "#ffff00"},
                {"range": [101, 150], "color": "#ff7e00"},
                {"range": [151, 200], "color": "#ff0000"},
                {"range": [201, 300], "color": "#8f3f97"},
            ],
        },
    ))
    fig.update_layout(
        height=250, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#333"
    )
    return fig


def forecast_bar_chart(predictions: dict) -> go.Figure:
    """Coloured bar chart for 3-day forecast."""
    days  = list(predictions.keys())
    vals  = list(predictions.values())
    cats  = [get_aqi_category(v)[0] for v in vals]
    cols  = [get_aqi_category(v)[1] for v in vals]

    fig = go.Figure(go.Bar(
        x=days, y=vals,
        marker_color=cols,
        text=[f"{v:.0f}" for v in vals],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>AQI: %{y:.0f}<extra></extra>",
    ))
    fig.add_hline(y=HAZARDOUS_THRESHOLD, line_dash="dash",
                  line_color="red", annotation_text="⚠️ Alert threshold")
    fig.update_layout(
        title="3-Day AQI Forecast",
        yaxis_title="AQI",
        yaxis_range=[0, max(vals) * 1.25 + 20],
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#333",
    )
    return fig


def shap_bar_chart(importance: dict) -> go.Figure:
    """Horizontal bar chart of feature importances."""
    if not importance:
        return None
    sorted_items = sorted(importance.items(), key=lambda x: x[1])[-12:]
    features, values = zip(*sorted_items)

    fig = go.Figure(go.Bar(
        x=list(values), y=list(features),
        orientation="h",
        marker_color="#4a90e2",
    ))
    fig.update_layout(
        title="Feature Importance (SHAP)",
        xaxis_title="Mean |SHAP value|",
        height=360,
        margin=dict(l=150),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#333",
    )
    return fig


# ── AQI reference table ───────────────────────────────────────────────────────

def aqi_reference_table() -> pd.DataFrame:
    rows = []
    for (lo, hi), (cat, col) in AQI_CATEGORIES.items():
        rows.append({"Range": f"{lo}–{hi}", "Category": cat, "Colour": col})
    return pd.DataFrame(rows)


# ── Main layout ───────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown(
        f'<p class="main-title">🌍 AQI Predictor</p>'
        f'<p class="subtitle">3-day Air Quality Forecast for {CITY_NAME}</p>',
        unsafe_allow_html=True,
    )

    # Refresh button + last updated
    col_refresh, col_ts = st.columns([1, 4])
    with col_refresh:
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()

    # Load data
    with st.spinner("Loading predictions…"):
        data = get_predictions()

    if not data:
        st.error("Could not load prediction data. Check your API keys and run backfill.")
        st.stop()

    with col_ts:
        ts = data.get("last_updated", "")
        if ts:
            dt = datetime.fromisoformat(ts)
            st.caption(f"Last updated: {dt.strftime('%Y-%m-%d %H:%M')} UTC")

    # ── Alerts ────────────────────────────────────────────────────────────────
    alerts = data.get("alerts", [])
    if alerts:
        st.markdown("### ⚠️ Air Quality Alerts")
        for alert in alerts:
            st.markdown(
                f'<div class="alert-box">{alert["message"]}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="info-box">✅ No hazardous AQI levels forecast for the next 3 days.</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Current AQI + Forecast bars ───────────────────────────────────────────
    col1, col2 = st.columns([1, 2])

    with col1:
        current = data.get("current_aqi", 0)
        st.plotly_chart(aqi_gauge(current, "Current AQI"), use_container_width=True)
        category, colour = get_aqi_category(current)
        st.markdown(
            f'<div class="aqi-card" style="background:{colour}22; border: 2px solid {colour};">'
            f'<div class="aqi-label" style="color:{colour}; font-weight:700;">{category}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    with col2:
        preds = data.get("predictions", {})
        if preds:
            st.plotly_chart(forecast_bar_chart(preds), use_container_width=True)

    st.divider()

    # ── 3-Day Cards ───────────────────────────────────────────────────────────
    st.markdown("### 📅 Day-by-Day Forecast")
    pred_cols = st.columns(len(preds) if preds else 3)

    for col, (day, aqi_val) in zip(pred_cols, (preds or {}).items()):
        category, colour = get_aqi_category(aqi_val)
        with col:
            st.markdown(
                f'<div class="aqi-card" style="background:{colour}22; border: 2px solid {colour};">'
                f'<div class="aqi-value" style="color:{colour};">{aqi_val:.0f}</div>'
                f'<div class="aqi-label">{day}</div>'
                f'<div class="aqi-label" style="color:{colour}; font-weight:600;">{category}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # ── SHAP Feature Importance ───────────────────────────────────────────────
    importance = data.get("feature_importance", {})
    col_shap, col_ref = st.columns([3, 2])

    with col_shap:
        if importance:
            fig_shap = shap_bar_chart(importance)
            if fig_shap:
                st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("Feature importance will appear after model training.")

    with col_ref:
        st.markdown("### 📋 AQI Reference")
        ref_df = aqi_reference_table()
        st.dataframe(
            ref_df.drop(columns=["Colour"]),
            hide_index=True,
            use_container_width=True,
        )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "Data sources: AQICN · OpenWeatherMap · Hopsworks Feature Store  |  "
        "Models: Ridge · Random Forest · XGBoost · LSTM  |  "
        "Explainability: SHAP"
    )


if __name__ == "__main__":
    main()
