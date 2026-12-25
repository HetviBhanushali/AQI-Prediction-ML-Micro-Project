# AQI Prediction System

A machine learning micro project that predicts the **Air Quality Index (AQI)** for 26 Indian cities with **XGBoost**, served through a multi-page **Streamlit** app.

## Features

- **Overview page:** project summary, model and dataset details, and result visualizations.
- **Dashboard:** AQI trend over time, monthly average AQI, and average PM2.5, PM10, NO2 and CO levels for a selected city.
- **Prediction:** predicts AQI from a city's most recent record in the dataset, shows it on a gauge with a health message, and compares it with the recorded AQI.

No live API is used. All readings come from the historical dataset, and the zone selector is for display only (every zone in a city gets the same prediction).

## Tech Stack

Python 3.11+, XGBoost, scikit-learn, pandas, NumPy, Plotly, Matplotlib, Streamlit, joblib

## Dataset

`data/eda_dataset.csv` holds 578,795 hourly records from 2015 to 2020.

| Group | Columns |
|---|---|
| Location | City (label encoded, see `utils/mapping.py`) |
| Pollutants | PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene |
| Time | Year, Month, Day, Hour, Minute |
| Target | AQI (`AQI_Bucket` is dropped before training) |

## Model

`XGBRegressor` with the following settings:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 8 |
| `learning_rate` | 0.05 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |

Engineered features are `aqi_lag1`, `aqi_lag2`, `aqi_lag3`, `aqi_roll3` and `aqi_roll6`. The data is sorted by time and split 80/20 without shuffling.

### Results (from the notebook)

| Metric | Value |
|---|---|
| R² | 0.959 |
| RMSE | 26.04 |
| MAE | 15.03 |

Read these together with the limitations below.

## Known Limitations

- **Target leakage:** the rolling averages in training include the current row's AQI, which is the value being predicted. The reported scores are therefore likely higher than real forecasting performance.
- **Lags mix cities:** lag and rolling features are computed on the whole time-sorted dataset without grouping by city.
- **Training and app differ:** the app computes these features per city and from past records only, so its accuracy may not match the scores above.
- **AQI categories:** the app uses four simplified bands (Good, Moderate, Poor, Severe), not the six official CPCB categories.

## Project Structure

```
AQI-Prediction-ML-Micro-Project/
├── main.py                  # Overview page (entry point)
├── pages/
│   ├── 2_Dashboard.py
│   └── 3_Prediction.py
├── utils/
│   ├── lag_features.py      # Record lookup and lag features
│   ├── load_models.py       # Cached model loading
│   └── mapping.py           # City and zone mappings
├── CODES/XGBoost.ipynb      # Training notebook
├── data/eda_dataset.csv
├── models/xgb_model.pkl
├── assets/                  # Images used on the overview page
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Getting Started

```bash
git clone https://github.com/HetviBhanushali/AQI-Prediction-ML-Micro-Project.git
cd AQI-Prediction-ML-Micro-Project

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run main.py
```

Or, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run streamlit run main.py
```

Run the app from the project root, because the data and model paths are relative.

To retrain, open `CODES/XGBoost.ipynb`. It expects `eda_dataset.csv` in its working directory and saves `xgb_model_neha.pkl`; rename that to `xgb_model.pkl` and move it to `models/`.

## Screenshots

### Dataset
![Dataset visualizations](assets/data.png)

### Model Training and Evaluation
![Model training and evaluation](assets/model.png)

### Prediction Results
![Prediction results](assets/predict.png)

## Author

**Hetvi Bhanushali**
Computer Engineering, Shah & Anchor Kutchhi Engineering College, Mumbai
