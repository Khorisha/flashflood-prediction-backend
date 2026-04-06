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
# Load models once at startup
# ---------------------------------------------------------------------------

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

FEATURE_COLS = [
    'Rainfall_mmhr', 'Temperature_C', 'Humidity_pct', 'Pressure_hPa',
    'WindSpeed_ms', 'WindDir_deg', 'SoilMoist_top_m3', 'SoilMoist_deep_m3',
    'API', 'Rain_sum_3h', 'Rain_sum_6h', 'Rain_sum_12h', 'Rain_sum_24h',
    'CFSI', 'Rainfall_gradient_3h', 'Month'
]

WEATHER_VARS = (
    "temperature_2m,relative_humidity_2m,precipitation,"
    "pressure_msl,wind_speed_10m,wind_direction_10m,"
    "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm"
)

PORT_LOUIS_LAT =  -20.1609
PORT_LOUIS_LON =   57.5012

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
# Hardcoded risk zones  (lng = longitude, consistent with frontend Leaflet)
# ---------------------------------------------------------------------------

ZONES = [
    {"id": 1, "name": "Riche Terre",           "lat": -20.1347, "lng": 57.5156,
     "risk_level": "HIGH",   "risk_score": 0.85, "radius_m": 600,
     "description": "Low-lying area prone to rapid waterlogging"},
    {"id": 2, "name": "Plaine Verte",          "lat": -20.1598, "lng": 57.5089,
     "risk_level": "HIGH",   "risk_score": 0.82, "radius_m": 500,
     "description": "Dense urban area with poor drainage"},
    {"id": 3, "name": "Vallée Pitot",          "lat": -20.1623, "lng": 57.5021,
     "risk_level": "HIGH",   "risk_score": 0.79, "radius_m": 400,
     "description": "Valley catchment, water channels overflow fast"},
    {"id": 4, "name": "Port Louis Waterfront", "lat": -20.1619, "lng": 57.5018,
     "risk_level": "MEDIUM", "risk_score": 0.55, "radius_m": 300,
     "description": "Near sea level, tidal surge risk"},
    {"id": 5, "name": "Champ de Mars",         "lat": -20.1563, "lng": 57.5064,
     "risk_level": "LOW",    "risk_score": 0.20, "radius_m": 400,
     "description": "Elevated area with better drainage"},
    {"id": 6, "name": "Caudan",                "lat": -20.1630, "lng": 57.4982,
     "risk_level": "MEDIUM", "risk_score": 0.48, "radius_m": 350,
     "description": "Reclaimed land, moderate drainage"},
    {"id": 7, "name": "Tranquebar",            "lat": -20.1682, "lng": 57.5034,
     "risk_level": "HIGH",   "risk_score": 0.77, "radius_m": 500,
     "description": "Flood-prone area near Riviere Lataniers"},
    {"id": 8, "name": "Saline",                "lat": -20.1490, "lng": 57.5132,
     "risk_level": "MEDIUM", "risk_score": 0.45, "radius_m": 450,
     "description": "Industrial zone, surface runoff risk"},
]

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_features(hourly_dict, timestamps):
    df = pd.DataFrame()
    df['timestamp'] = pd.to_datetime(timestamps)

    precip = np.array(hourly_dict.get('precipitation', [0.0] * len(timestamps)), dtype=float)
    df['Rainfall_mmhr']     = np.where(precip >= 2.0, precip * 1.6, precip)
    df['Temperature_C']     = np.array(hourly_dict.get('temperature_2m',           [0.0] * len(timestamps)), dtype=float)
    df['Humidity_pct']      = np.array(hourly_dict.get('relative_humidity_2m',     [0.0] * len(timestamps)), dtype=float)
    df['Pressure_hPa']      = np.array(hourly_dict.get('pressure_msl',             [0.0] * len(timestamps)), dtype=float)
    df['WindSpeed_ms']      = np.array(hourly_dict.get('wind_speed_10m',           [0.0] * len(timestamps)), dtype=float)
    df['WindDir_deg']       = np.array(hourly_dict.get('wind_direction_10m',       [0.0] * len(timestamps)), dtype=float)
    df['SoilMoist_top_m3']  = np.array(hourly_dict.get('soil_moisture_0_to_7cm',  [0.0] * len(timestamps)), dtype=float)
    df['SoilMoist_deep_m3'] = np.array(hourly_dict.get('soil_moisture_7_to_28cm', [0.0] * len(timestamps)), dtype=float)

    df.fillna(0.0, inplace=True)

    # Antecedent Precipitation Index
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
    mean_temp = df['Temperature_C'].mean() or 1.0
    pwi       = (df['Humidity_pct'] / 100.0) * (df['Temperature_C'] / mean_temp)
    soil_sat  = np.clip(df['SoilMoist_top_m3'] / 0.35, 0.0, 1.0)
    api_max   = df['API'].max()
    api_norm  = df['API'] / (api_max + 1e-8)
    df['CFSI'] = api_norm * soil_sat * pwi

    df['Rainfall_gradient_3h'] = df['Rainfall_mmhr'].diff(3).fillna(0.0)
    df['Month'] = df['timestamp'].dt.month

    return df[FEATURE_COLS + ['timestamp']].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Ensemble prediction (single window)
# ---------------------------------------------------------------------------

def _prob_to_risk(prob):
    if prob < 0.30:
        return "LOW"
    if prob < 0.60:
        return "MEDIUM"
    return "HIGH"

def run_ensemble(feature_df):
    """Run 3-model ensemble on the last 24 rows. Returns dict with risk info."""
    values = feature_df[FEATURE_COLS].values
    scaled = SCALER.transform(values)
    seq    = scaled[-24:].reshape(1, 24, 16)
    month  = int(feature_df['Month'].iloc[-1])

    cal_probs = []
    for model, iso in zip(MODELS, CALIBRATORS):
        raw = float(model.predict(seq, verbose=0)[0][0])
        cal = float(iso.predict([raw])[0])
        cal_probs.append(cal)

    prob = float(np.mean(cal_probs))

    season    = "wet" if month in [11, 12, 1, 2, 3, 4] else "dry"
    threshold = 0.35  if season == "wet" else 0.45

    return {
        "probability":    prob,
        "risk_level":     _prob_to_risk(prob),
        "season":         season,
        "threshold_used": threshold,
    }

# ---------------------------------------------------------------------------
# Batch ensemble prediction (all windows in one pass — used for forecast)
# ---------------------------------------------------------------------------

def run_ensemble_batch(scaled_all):
    """
    scaled_all: (N, 16) array of scaled features.
    Builds sliding windows of 24 and predicts all at once.
    Returns list of (index, prob) tuples for windows where i >= 23.
    """
    n = len(scaled_all)
    if n < 24:
        return []

    windows = np.stack([scaled_all[i - 23: i + 1] for i in range(23, n)])  # (W, 24, 16)

    all_cal = []
    for model, iso in zip(MODELS, CALIBRATORS):
        raw = model.predict(windows, verbose=0).flatten()  # (W,)
        cal = np.array(iso.predict(raw.tolist()), dtype=float)
        all_cal.append(cal)

    probs = np.mean(all_cal, axis=0)  # (W,)
    return [(23 + j, float(p)) for j, p in enumerate(probs)]

# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def get_shap(feature_df):
    try:
        values = feature_df[FEATURE_COLS].values
        scaled = SCALER.transform(values)

        n_windows = max(len(scaled) - 24 + 1, 0)
        n_bg      = min(50, n_windows)
        if n_bg == 0:
            raise ValueError("Not enough rows for SHAP background")

        background  = np.stack([scaled[i: i + 24] for i in range(n_bg)])
        seq         = scaled[-24:].reshape(1, 24, 16)
        explainer   = shap.GradientExplainer(model_seed42, background)
        shap_vals   = explainer.shap_values(seq)

        arr = np.array(shap_vals[0] if isinstance(shap_vals, list) else shap_vals)
        summed = arr.sum(axis=1)[0]  # (16,)
        return {FEATURE_COLS[i]: float(summed[i]) for i in range(len(FEATURE_COLS))}

    except Exception as e:
        print("SHAP failed:", e)
        traceback.print_exc()
        return {col: 0.0 for col in FEATURE_COLS}

# ---------------------------------------------------------------------------
# Weather fetch helpers
# ---------------------------------------------------------------------------

def _fetch_weather(url, params):
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data       = resp.json()
    hourly     = data["hourly"]
    timestamps = hourly.pop("time")
    return build_features(hourly, timestamps)

def _fetch_archive(start_date, end_date):
    return _fetch_weather(
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude":   PORT_LOUIS_LAT,
            "longitude":  PORT_LOUIS_LON,
            "start_date": start_date,
            "end_date":   end_date,
            "hourly":     WEATHER_VARS,
            "timezone":   "Indian/Mauritius",
        }
    )

def _fetch_forecast_api():
    return _fetch_weather(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude":      PORT_LOUIS_LAT,
            "longitude":     PORT_LOUIS_LON,
            "hourly":        WEATHER_VARS,
            "forecast_days": 7,
            "timezone":      "Indian/Mauritius",
        }
    )

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "GRU Ensemble 3-seed"})


@app.route("/api/zones", methods=["GET"])
def zones():
    return jsonify({"zones": ZONES})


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
        requested_dt = datetime.strptime(date_str, "%Y-%m-%d")
        hour         = int(hour)
    except (ValueError, TypeError):
        return jsonify({"error": "invalid date or hour"}), 400

    start_date = (requested_dt - timedelta(days=3)).strftime("%Y-%m-%d")

    # Try archive first; fall back to forecast API (covers today / near future)
    feature_df = None
    try:
        feature_df = _fetch_archive(start_date, date_str)
    except Exception as e:
        print("Archive API failed:", e)

    if feature_df is None or len(feature_df) < 24:
        try:
            feature_df = _fetch_forecast_api()
        except Exception as e2:
            print("Forecast fallback failed:", e2)
            return jsonify({"error": "weather data unavailable"}), 503

    # Filter up to requested date + hour
    cutoff     = pd.Timestamp(f"{date_str} {hour:02d}:00:00")
    feature_df = feature_df[feature_df["timestamp"] <= cutoff].reset_index(drop=True)

    if len(feature_df) < 24:
        return jsonify({"error": "not enough historical data for requested date/hour"}), 400

    try:
        pred = run_ensemble(feature_df)
    except Exception as e:
        print("Prediction failed:", e)
        traceback.print_exc()
        return jsonify({"error": "prediction failed"}), 500

    shap_dict = get_shap(feature_df)

    last = feature_df.iloc[-1]
    weather = {
        "temperature":   round(float(last["Temperature_C"]),   1),
        "humidity":      round(float(last["Humidity_pct"]),     1),
        "rainfall_mmhr": round(float(last["Rainfall_mmhr"]),    2),
        "pressure":      round(float(last["Pressure_hPa"]),     1),
        "wind_speed":    round(float(last["WindSpeed_ms"]),     1),
    }

    return jsonify({
        "date":           date_str,
        "hour":           hour,
        "probability":    round(pred["probability"], 4),
        "risk_level":     pred["risk_level"],
        "season":         pred["season"],
        "threshold_used": pred["threshold_used"],
        "shap_values":    shap_dict,
        "weather":        weather,
    })


@app.route("/api/forecast", methods=["GET"])
def forecast():
    try:
        feature_df = _fetch_forecast_api()
    except Exception as e:
        print("Forecast fetch failed:", e)
        traceback.print_exc()
        return jsonify({"error": "weather data unavailable"}), 503

    # Batch predict all valid 24-hour windows in one pass
    values    = feature_df[FEATURE_COLS].values
    scaled    = SCALER.transform(values)
    idx_probs = run_ensemble_batch(scaled)  # [(row_index, prob), ...]

    # Map row index → probability
    prob_map = {idx: prob for idx, prob in idx_probs}

    feature_df["date_only"] = feature_df["timestamp"].dt.date
    unique_days = sorted(feature_df["date_only"].unique())[:7]

    days = []
    for day_date in unique_days:
        day_str  = str(day_date)
        day_rows = feature_df[feature_df["date_only"] == day_date]

        hours      = []
        day_probs  = []

        for row_i, row in day_rows.iterrows():
            prob = prob_map.get(row_i)
            hours.append({"hour": int(row["timestamp"].hour), "probability": prob})
            if prob is not None:
                day_probs.append(prob)

        peak_prob = max(day_probs) if day_probs else 0.0

        days.append({
            "date":             day_str,
            "day_name":         datetime.strptime(day_str, "%Y-%m-%d").strftime("%A"),
            "risk_level":       _prob_to_risk(peak_prob),
            "peak_probability": round(peak_prob, 4),
            "hours":            hours,
        })

    return jsonify({"days": days})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
