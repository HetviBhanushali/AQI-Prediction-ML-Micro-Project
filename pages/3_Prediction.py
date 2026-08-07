
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import datetime as dt

from utils.load_models import load_xgb_model
from utils.mapping import reverse_city_mapping, get_zones_for_city
from utils.lag_features import get_record_features

st.set_page_config(page_title="AQI Prediction", layout="wide")

st.markdown("""
<style>
div[data-testid="stMetric"] {
    background: rgba(120, 120, 120, 0.08);
    border-radius: 10px;
    padding: 12px 16px 8px 16px;
}
div[data-testid="stMetricLabel"] { font-weight: 600; opacity: 0.75; }
.aqi-result-card {
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    color: white;
}
.aqi-result-card h1 { font-size: 3.2rem; margin: 0; }
.aqi-result-card p { margin: 4px 0 0 0; font-size: 1.1rem; opacity: 0.95; }
</style>
""", unsafe_allow_html=True)

st.title("AQI Prediction")

# ---------------------------
# CITY & ZONE SELECT
# ---------------------------
col_c, col_z = st.columns(2)
with col_c:
    city = st.selectbox("City", list(reverse_city_mapping.keys()))
with col_z:
    zone = st.selectbox("Zone", get_zones_for_city(city))

city_encoded = reverse_city_mapping[city]

# Always the most recent record on file - its pollutant readings, and its
# lag/rolling AQI features computed from every real record before it in
# this city's history (see utils/lag_features.py).
record = get_record_features(city_encoded, target_datetime=None)

if record is None:
    st.error(f"No historical records on file for {city}.")
    st.stop()

used_dt = dt.datetime(record["year"], record["month"], record["day"], record["hour"], record["minute"])

pollutants = record["pollutants"]
lags = record["lags"]

# ---------------------------
# READ-ONLY VALUES FOR THAT RECORD
# ---------------------------
st.markdown("#### Pollutant Readings")
r1, r2, r3, r4 = st.columns(4)
r1.metric("PM2.5", f"{pollutants['pm25']} µg/m³")
r2.metric("PM10", f"{pollutants['pm10']} µg/m³")
r3.metric("NO2", f"{pollutants['no2']} µg/m³")
r4.metric("SO2", f"{pollutants['so2']} µg/m³")

r5, r6, r7, r8 = st.columns(4)
r5.metric("O3", f"{pollutants['o3']} µg/m³")
r6.metric("CO", f"{pollutants['co']} mg/m³")
r7.metric("NH3", f"{pollutants['nh3']} µg/m³")
r8.metric("NOx", f"{pollutants['nox']} µg/m³")

with st.expander("Benzene / Toluene / Xylene (also from this record)"):
    b1, b2, b3 = st.columns(3)
    b1.metric("Benzene", f"{pollutants['benzene']} µg/m³")
    b2.metric("Toluene", f"{pollutants['toluene']} µg/m³")
    b3.metric("Xylene", f"{pollutants['xylene']} µg/m³")

st.markdown("---")

# ---------------------------
# PREDICT
# ---------------------------
if st.button("🌤️ Predict AQI", use_container_width=True, type="primary"):
    try:
        model = load_xgb_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    features = np.array([[
        city_encoded,
        pollutants["pm25"], pollutants["pm10"], pollutants["no"], pollutants["no2"],
        pollutants["nox"], pollutants["nh3"], pollutants["co"], pollutants["so2"], pollutants["o3"],
        pollutants["benzene"], pollutants["toluene"], pollutants["xylene"],
        record["year"], record["month"], record["day"], record["hour"], record["minute"],
        lags["aqi_lag1"], lags["aqi_lag2"], lags["aqi_lag3"], lags["aqi_roll3"], lags["aqi_roll6"],
    ]])

    try:
        pred = float(model.predict(features)[0])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    if pred <= 50:
        label, color, message = "Good", "#2ecc71", "Minimal or no health risk to the public."
    elif pred <= 100:
        label, color, message = "Moderate", "#f1c40f", "May cause breathing discomfort to people with lung disease, asthma, or heart conditions."
    elif pred <= 200:
        label, color, message = "Poor", "#e67e22", "May cause breathing discomfort to most people on prolonged exposure."
    else:
        label, color, message = "Severe", "#e74c3c", "Serious respiratory impact even on healthy people, severe effects on those with existing conditions."

    st.markdown("### Result")
    res_col, gauge_col = st.columns([1, 1])

    with res_col:
        st.markdown(
            f"""
            <div class="aqi-result-card" style="background:{color};">
                <h1>{round(pred, 1)}</h1>
                <p><b>{label}</b> · {zone}, {city}</p>
                <p>{message}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if record["actual_aqi"] is not None:
            diff = pred - record["actual_aqi"]
            st.metric(
                "Actual recorded AQI (ground truth for this timestamp)",
                f"{record['actual_aqi']:.1f}",
                delta=f"{diff:+.1f} vs. prediction",
                delta_color="off",
            )
        st.caption(
            f"AQI trend used (from all past records for {city}): "
            f"lag1={lags['aqi_lag1']}, lag2={lags['aqi_lag2']}, lag3={lags['aqi_lag3']}, "
            f"3-pt avg={lags['aqi_roll3']}, 6-pt avg={lags['aqi_roll6']}"
        )

    with gauge_col:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(pred, 1),
            gauge={
                "axis": {"range": [0, 500]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 50], "color": "#d5f5d5"},
                    {"range": [50, 100], "color": "#fdf3c8"},
                    {"range": [100, 200], "color": "#fbe0c4"},
                    {"range": [200, 300], "color": "#fbd0ce"},
                    {"range": [300, 500], "color": "#e6cce6"},
                ],
            },
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
