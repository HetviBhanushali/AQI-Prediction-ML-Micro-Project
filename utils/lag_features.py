# utils/lag_features.py
"""
Everything the Prediction page needs from data/eda_dataset.csv:
- a real historical record for a city (pollutant values + actual AQI)
- the point-in-time lag1/2/3 and rolling3/6 AQI features the XGBoost
  model was trained on (see CODES/XPBoost_Neha.ipynb)
- the date range of records available per city, so the UI can only let
  users pick dates that actually exist

No live API involved - this is the single source of truth.
"""

import os
import pandas as pd
import streamlit as st

DATA_PATH = os.path.join("data", "eda_dataset.csv")

POLLUTANT_COLUMNS = {
    "pm25": "PM2.5", "pm10": "PM10", "no": "NO", "no2": "NO2", "nox": "NOx",
    "nh3": "NH3", "co": "CO", "so2": "SO2", "o3": "O3",
    "benzene": "Benzene", "toluene": "Toluene", "xylene": "Xylene",
}


@st.cache_data
def _load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["datetime"] = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    return df


@st.cache_data
def get_city_series(city_encoded: int) -> pd.DataFrame:
    """This city's rows, sorted chronologically."""
    df = _load_dataset()
    return df[df["City"] == city_encoded].sort_values("datetime").reset_index(drop=True)


@st.cache_data
def get_city_date_range(city_encoded: int):
    """(min_date, max_date) of records on file for this city, as date objects."""
    city_df = get_city_series(city_encoded)
    if city_df.empty:
        return None, None
    return city_df["datetime"].min().date(), city_df["datetime"].max().date()


@st.cache_data
def get_city_pollutant_means(city_encoded: int) -> dict:
    """Historical average concentration per pollutant for this city - the
    fallback used only if a city somehow has zero records."""
    df = _load_dataset()
    city_df = df[df["City"] == city_encoded]
    means = {}
    for key, col in POLLUTANT_COLUMNS.items():
        series = city_df[col].dropna()
        means[key] = round(float(series.mean()), 2) if len(series) else 0.0
    return means


def _lags_at(aqi_values: list, idx: int, city_mean: float) -> dict:
    """
    Point-in-time lag1/2/3 and rolling3/6, computed only from records
    strictly BEFORE position idx in the city's own chronological series
    (mirrors AQI.shift(1/2/3) / rolling(3/6).mean() from training, without
    leaking the target row itself). Falls back to the city's mean AQI
    for any missing history near the start of the series.
    """
    def back(n):
        j = idx - n
        return aqi_values[j] if j >= 0 else city_mean

    lag1, lag2, lag3 = back(1), back(2), back(3)
    last3 = [back(i) for i in range(1, 4)]
    last6 = [back(i) for i in range(1, 7)]

    return {
        "aqi_lag1": round(lag1, 2),
        "aqi_lag2": round(lag2, 2),
        "aqi_lag3": round(lag3, 2),
        "aqi_roll3": round(sum(last3) / 3, 2),
        "aqi_roll6": round(sum(last6) / 6, 2),
    }


def get_record_features(city_encoded: int, target_datetime=None) -> dict:
    """
    Returns a dict describing the real historical record closest to
    target_datetime for this city (or the most recent record on file if
    target_datetime is None), including:
      - pollutants: dict of pm25/pm10/no/no2/nox/nh3/co/so2/o3/benzene/toluene/xylene
      - datetime parts: year, month, day, hour, minute
      - actual_aqi: the AQI value CPCB recorded for that row (float or None)
      - lags: aqi_lag1/2/3, aqi_roll3/6 (point-in-time, no leakage)
    Returns None if this city has no records at all.
    """
    city_df = get_city_series(city_encoded)
    if city_df.empty:
        return None

    if target_datetime is None:
        idx = len(city_df) - 1
    else:
        target_ts = pd.Timestamp(target_datetime)
        idx = (city_df["datetime"] - target_ts).abs().idxmin()
        idx = city_df.index.get_loc(idx)

    row = city_df.iloc[idx]

    pollutants = {}
    for key, col in POLLUTANT_COLUMNS.items():
        val = row[col]
        pollutants[key] = round(float(val), 2) if pd.notna(val) else 0.0

    aqi_values = city_df["AQI"].tolist()
    city_mean_aqi = float(city_df["AQI"].dropna().mean()) if city_df["AQI"].notna().any() else 0.0
    lags = _lags_at(aqi_values, idx, city_mean_aqi)

    actual_aqi = float(row["AQI"]) if pd.notna(row["AQI"]) else None

    return {
        "pollutants": pollutants,
        "year": int(row["Year"]), "month": int(row["Month"]), "day": int(row["Day"]),
        "hour": int(row["Hour"]), "minute": int(row["Minute"]),
        "actual_aqi": actual_aqi,
        "lags": lags,
    }
