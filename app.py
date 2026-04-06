import os
import pickle
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import shap
from flask import Flask, jsonify, request
from flask_cors import CORS
from tensorflow import keras

app = Flask(__name__)
CORS(app, origins="*")

# ---------------------------------------------------------------------------
# Load models once at startup — not per request
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "model")

FEATURE_COLS = [
    'Rainfall_mmhr', 'Temperature_C', 'Humidity_pct', 'Pressure_hPa',
    'WindSpeed_ms', 'WindDir_deg', 'SoilMoist_top_m3', 'SoilMoist_deep_m3',
    'API', 'Rain_sum_3h', 'Rain_sum_6h', 'Rain_sum_12h', 'Rain_sum_24h',
    'CFSI', 'Rainfall_gradient_3h', 'Month'
]

print("Loading models...")

model_seed42  = keras.models.load_model(os.path.join(MODEL_DIR, "gru_ensemble_seed42.keras"))
model_seed123 = keras.models.load_model(os.path.join(MODEL_DIR, "gru_ensemble_seed123.keras"))
model_seed7   = keras.models.load_model(os.path.join(MODEL_DIR, "gru_ensemble_seed7.keras"))

MODELS = [model_seed42, model_seed123, model_seed7]

with open(os.path.join(MODEL_DIR, "gru_ensemble_iso_seed42.pkl"),  "rb") as f:
    iso_seed42  = pickle.load(f)
with open(os.path.join(MODEL_DIR, "gru_ensemble_iso_seed123.pkl"), "rb") as f:
    iso_seed123 = pickle.load(f)
with open(os.path.join(MODEL_DIR, "gru_ensemble_iso_seed7.pkl"),   "rb") as f:
    iso_seed7   = pickle.load(f)

CALIBRATORS = [iso_seed42, iso_seed123, iso_seed7]

with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    SCALER = pickle.load(f)

print("All models loaded.")

# ---------------------------------------------------------------------------
# Hardcoded zones
# ---------------------------------------------------------------------------

ZONES = [
    {"name": "Riche Terre",          "lat": -20.1347, "lon": 57.5156,
     "base_risk": "high",   "description": "Low-lying area prone to rapid waterlogging",     "radius_m": 600},
    {"name": "Plaine Verte",         "lat": -20.1598, "lon": 57.5089,
     "base_risk": "high",   "description": "Dense urban area with poor drainage",             "radius_m": 500},
    {"name": "Vallée Pitot",         "lat": -20.1623, "lon": 57.5021,
     "base_risk": "high",   "description": "Valley catchment, water channels overflow fast", "radius_m": 400},
    {"name": "Port Louis Waterfront","lat": -20.1619, "lon": 57.5018,
     "base_risk": "medium", "description": "Near sea level, tidal surge risk",               "radius_m": 300},
    {"name": "Champ de Mars",        "lat": -20.1563, "lon": 57.5064,
     "base_risk": "low",    "description": "Elevated area with better drainage",             "radius_m": 400},
    {"name": "Caudan",               "lat": -20.1630, "lon": 57.4982,
     "base_risk": "medium", "description": "Reclaimed land, moderate drainage",              "radius_m": 350},
    {"name": "Tranquebar",           "lat": -20.1682, "lon": 57.5034,
     "base_risk": "high",   "description": "Flood-prone area near Riviere Lataniers",       "radius_m": 500},
    {"name": "Saline",               "lat": -20.1490, "lon": 57.5132,
     "base_risk": "medium", "description": "Industrial zone, surface runoff risk",           "radius_m": 450},
]

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_features(hourly_dict, timestamps):
    """
    Build the 16-column feature DataFrame from raw Open-Meteo hourly data.
    hourly_dict: dict of lists (one per variable, same length as timestamps)
    timestamps:  list of datetime strings from the API
    """
    df = pd.DataFrame()

    df['timestamp'] = pd.to_datetime(timestamps)

    # Raw weather variables
    precip = np.array(hourly_dict.get('precipitation', [0.0] * len(timestamps)), dtype=float)
    df['Rainfall_mmhr']      = np.where(precip >= 2.0, precip * 1.6, precip)
    df['Temperature_C']      = np.array(hourly_dict.get('temperature_2m',           [0.0] * len(timestamps)), dtype=float)
    df['Humidity_pct']       = np.array(hourly_dict.get('relative_humidity_2m',     [0.0] * len(timestamps)), dtype=float)
    df['Pressure_hPa']       = np.array(hourly_dict.get('pressure_msl',             [0.0] * len(timestamps)), dtype=float)
    df['WindSpeed_ms']       = np.array(hourly_dict.get('wind_speed_10m',           [0.0] * len(timestamps)), dtype=float)
    df['WindDir_deg']        = np.array(hourly_dict.get('wind_direction_10m',       [0.0] * len(timestamps)), dtype=float)
    df['SoilMoist_top_m3']   = np.array(hourly_dict.get('soil_moisture_0_to_7cm',  [0.0] * len(timestamps)), dtype=float)
    df['SoilMoist_deep_m3']  = np.array(hourly_dict.get('soil_moisture_7_to_28cm', [0.0] * len(timestamps)), dtype=float)

    # Fill any NaNs from the API with 0 before computing derived features
    df.fillna(0.0, inplace=True)

    # Antecedent Precipitation Index (API)
    api_vals = np.zeros(len(df))
    for i in range(1, len(df)):
        api_vals[i] = df['Rainfall_mmhr'].iloc[i] + 0.90 * api_vals[i - 1]
    df['API'] = api_vals

    # Rolling sums
    df['Rain_sum_3h']  = df['Rainfall_mmhr'].rolling(3,  min_periods=1).sum()
    df['Rain_sum_6h']  = df['Rainfall_mmhr'].rolling(6,  min_periods=1).sum()
    df['Rain_sum_12h'] = df['Rainfall_mmhr'].rolling(12, min_periods=1).sum()
    df['Rain_sum_24h'] = df['Rainfall_mmhr'].rolling(24, min_periods=1).sum()

    # CFSI
    mean_temp       = df['Temperature_C'].mean()
    if mean_temp == 0:
        mean_temp = 1.0
    pwi             = (df['Humidity_pct'] / 100.0) * (df['Temperature_C'] / mean_temp)
    soil_sat        = np.clip(df['SoilMoist_top_m3'] / 0.35, 0.0, 1.0)
    api_max         = df['API'].max()
    api_norm        = df['API'] / (api_max + 1e-8)
    df['CFSI']      = api_norm * soil_sat * pwi

    # Rainfall gradient
    df['Rainfall_gradient_3h'] = df['Rainfall_mmhr'].diff(3).fillna(0.0)

    # Month
    df['Month'] = df['timestamp'].dt.month

    return df[FEATURE_COLS + ['timestamp']].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def run_ensemble(feature_df):
    """
    Scale features, take last 24 rows, run 3-model ensemble with isotonic
    calibration. Returns a dict with probability, risk_level, season, threshold.
    """
    values  = feature_df[FEATURE_COLS].values
    scaled  = SCALER.transform(values)
    seq     = scaled[-24:].reshape(1, 24, 16)

    month   = int(feature_df['Month'].iloc[-1])

    cal_probs = []
    for model, iso in zip(MODELS, CALIBRATORS):
        raw_prob = float(model.predict(seq, verbose=0)[0][0])
        cal_prob = float(iso.predict([raw_prob])[0])
        cal_probs.append(cal_prob)

    ensemble_prob = float(np.mean(cal_probs))

    # Season and threshold
    if month in [11, 12, 1, 2, 3, 4]:
        season    = "wet"
        threshold = 0.35
    else:
        season    = "dry"
        threshold = 0.45

    # Risk level
    if ensemble_prob < 0.30:
        risk_level = "low"
    elif ensemble_prob < 0.60:
        risk_level = "medium"
    else:
        risk_level = "high"

    return {
        "probability":    ensemble_prob,
        "risk_level":     risk_level,
        "season":         season,
        "threshold_used": threshold,
    }

# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def get_shap(feature_df):
    """
    Compute SHAP values using GradientExplainer on the seed42 model only.
    Returns a dict mapping feature name to float.
    On any failure, returns zeros for all features.
    """
    try:
        values = feature_df[FEATURE_COLS].values
        scaled = SCALER.transform(values)

        n_windows  = max(len(scaled) - 24 + 1, 0)
        n_bg       = min(50, n_windows)

        if n_bg == 0:
            raise ValueError("Not enough rows to build background windows")

        background = np.stack(
            [scaled[i: i + 24] for i in range(n_bg)],
            axis=0
        )  # shape (n_bg, 24, 16)

        seq = scaled[-24:].reshape(1, 24, 16)

        explainer   = shap.GradientExplainer(model_seed42, background)
        shap_vals   = explainer.shap_values(seq)  # shape (1, 24, 16) or list

        # Handle both list (binary) and array output
        if isinstance(shap_vals, list):
            shap_arr = np.array(shap_vals[0])
        else:
            shap_arr = np.array(shap_vals)

        # Sum over time axis → (1, 16)
        summed = shap_arr.sum(axis=1)  # (1, 16)
        row    = summed[0]             # (16,)

        return {FEATURE_COLS[i]: float(row[i]) for i in range(len(FEATURE_COLS))}

    except Exception as e:
        print("SHAP failed:", e)
        traceback.print_exc()
        return {col: 0.0 for col in FEATURE_COLS}

# ---------------------------------------------------------------------------
# Helper — fetch Open-Meteo and build features
# ---------------------------------------------------------------------------

def _fetch_and_build(url, params):
    """
    Fetch hourly data from Open-Meteo and return a feature DataFrame.
    Raises requests.RequestException on network failure.
    """
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data       = resp.json()
    hourly     = data["hourly"]
    timestamps = hourly.pop("time")
    return build_features(hourly, timestamps)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "GRU Ensemble 3-seed"})


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    if not body:
        return jsonify({"error": "request body required"}), 400

    date_str = body.get("date")
    hour     = body.get("hour")

    if date_str is None or hour is None:
        return jsonify({"error": "date and hour are required"}), 400

    try:
        requested_date = datetime.strptime(date_str, "%Y-%m-%d")
        hour           = int(hour)
    except (ValueError, TypeError):
        return jsonify({"error": "invalid date or hour"}), 400

    start_date = (requested_date - timedelta(days=3)).strftime("%Y-%m-%d")

    # Fetch archive weather data
    try:
        feature_df = _fetch_and_build(
            "https://archive-api.open-meteo.com/v1/archive",
            {
                "latitude":   -20.1609,
                "longitude":   57.5012,
                "start_date":  start_date,
                "end_date":    date_str,
                "hourly":      "temperature_2m,relative_humidity_2m,precipitation,"
                               "pressure_msl,wind_speed_10m,wind_direction_10m,"
                               "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                "timezone":    "Indian/Mauritius",
            }
        )
    except Exception as e:
        print("Open-Meteo archive fetch failed:", e)
        traceback.print_exc()
        return jsonify({"error": "weather data unavailable"}), 503

    # Filter up to requested date + hour
    cutoff = pd.Timestamp(f"{date_str} {hour:02d}:00:00")
    feature_df = feature_df[feature_df["timestamp"] <= cutoff].reset_index(drop=True)

    if len(feature_df) < 24:
        return jsonify({"error": "not enough data"}), 400

    # Run prediction
    try:
        pred = run_ensemble(feature_df)
    except Exception as e:
        print("Prediction failed:", e)
        traceback.print_exc()
        return jsonify({"error": "prediction failed"}), 500

    # Run SHAP
    shap_dict = get_shap(feature_df)

    # Last-row weather for display
    last = feature_df.iloc[-1]
    weather = {
        "temperature":   float(last["Temperature_C"]),
        "humidity":      float(last["Humidity_pct"]),
        "rainfall_mmhr": float(last["Rainfall_mmhr"]),
        "pressure":      float(last["Pressure_hPa"]),
        "wind_speed":    float(last["WindSpeed_ms"]),
    }

    return jsonify({
        "probability":    pred["probability"],
        "risk_level":     pred["risk_level"],
        "season":         pred["season"],
        "threshold_used": pred["threshold_used"],
        "shap_values":    shap_dict,
        "weather":        weather,
    })


@app.route("/api/forecast", methods=["GET"])
def forecast():
    # Fetch 7-day forecast from Open-Meteo
    try:
        feature_df = _fetch_and_build(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude":      -20.1609,
                "longitude":      57.5012,
                "hourly":         "temperature_2m,relative_humidity_2m,precipitation,"
                                  "pressure_msl,wind_speed_10m,wind_direction_10m,"
                                  "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                "forecast_days":  7,
                "timezone":       "Indian/Mauritius",
            }
        )
    except Exception as e:
        print("Open-Meteo forecast fetch failed:", e)
        traceback.print_exc()
        return jsonify({"error": "weather data unavailable"}), 503

    results = []

    # Group by day — iterate over the 7 unique dates in the data
    feature_df["date_only"] = feature_df["timestamp"].dt.date
    unique_days = sorted(feature_df["date_only"].unique())

    for day_date in unique_days[:7]:
        day_str  = str(day_date)
        day_name = datetime.strptime(day_str, "%Y-%m-%d").strftime("%A")

        hourly_probs = []
        max_prob     = None
        peak_hour    = None

        for h in range(24):
            cutoff = pd.Timestamp(f"{day_str} {h:02d}:00:00")
            subset = feature_df[feature_df["timestamp"] <= cutoff].reset_index(drop=True)

            if len(subset) < 24:
                hourly_probs.append(None)
                continue

            try:
                pred = run_ensemble(subset)
                prob = pred["probability"]
            except Exception as e:
                print(f"Forecast prediction failed for {day_str} h={h}:", e)
                hourly_probs.append(None)
                continue

            hourly_probs.append(prob)

            if max_prob is None or prob > max_prob:
                max_prob  = prob
                peak_hour = h

        # Determine overall day risk
        if max_prob is None:
            risk_level = "low"
            max_prob   = 0.0
        elif max_prob < 0.30:
            risk_level = "low"
        elif max_prob < 0.60:
            risk_level = "medium"
        else:
            risk_level = "high"

        results.append({
            "date":            day_str,
            "day_name":        day_name,
            "max_probability": max_prob,
            "risk_level":      risk_level,
            "peak_hour":       peak_hour,
            "hourly_probs":    hourly_probs,
        })

    return jsonify(results)


@app.route("/api/zones", methods=["GET"])
def zones():
    return jsonify(ZONES)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
