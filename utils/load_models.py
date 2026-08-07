import os
import streamlit as st
import joblib

MODEL_PATH = os.path.join("models", "xgb_model.pkl")


@st.cache_resource
def load_xgb_model():
    """
    Loads the trained XGBoost model once per server process (cached),
    instead of re-reading the pickle from disk on every prediction.
    """
    base_path = os.getcwd()
    model_path = os.path.join(base_path, MODEL_PATH)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Make sure models/xgb_model.pkl is present in the project."
        )
    return joblib.load(model_path)
