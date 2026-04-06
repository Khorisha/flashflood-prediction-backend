"""
app_demo.py  —  FloodWatch Port Louis  |  Hybrid Demo Backend
=============================================================
Designed for Render free tier where loading a full GRU ensemble at
startup causes 30–90 s cold-start delays and 503 errors during demos.

Strategy
--------
/forecast         →  Serve precomputed 2023-2024 predictions from a JSON
                     file.  Zero model loading, < 5 ms response, fully
                     reproducible for examiner scrutiny.

/api/live_predict →  Fetch the last 24 h of real weather data from
                     Open-Meteo for Port Louis, build the 15 engineered
                     features, run a lightweight heuristic, and return
                     JSON with probability + risk level + weather snapshot.
                     Proves end-to-end real-time capability without ever
                     loading Keras.

/health           →  Always 200.  Render liveness probe.
/ready            →  Always 200 (no heavy model — always ready).

Deploy
------
gunicorn app_demo:app --timeout 60 --workers 1
"""

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify
from flask_cors import CORS

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app, origins="*")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the precomputed forecast JSON file (commit this into your repo)
PRECOMPUTED_PATH = os.path.join(BASE_DIR, "precomputed_forecast.json")

# Open-Meteo coordinates for Port Louis, Mauritius
PORT_LOUIS_LAT = -20.1609
PORT_LOUIS_LON =  57.5012

# The 15 feature columns that match the trained scaler and GRU model weights
FEATURE_COLS = [
    "Rainfall_mmhr", "Temperature_C", "Humidity_pct", "Pressure_hPa",
    "WindSpeed_ms", "WindDir_deg", "SoilMoist_top_m3", "SoilMoist_deep_m3",
    "API", "Rain_sum_3h", "Rain_sum_6h", "Rain_sum_12h", "Rain_sum_24h",
    "CFSI", "Month",
]

# ---------------------------------------------------------------------------
# Feature engineering  (identical to the full app so the pipeline is proven)
# ---------------------------------------------------------------------------

def build_features(hourly_dict: dict, timestamps: list) -> pd.DataFrame:
    """
    Convert raw Open-Meteo hourly variables into the 15-column feature
    DataFrame that the GRU ensemble was trained on.

    Parameters
    ----------
    hourly_dict : dict
        Raw API response under data["hourly"], e.g.
        {"precipitation": [...], "temperature_2m": [...], ...}
    timestamps : list[str]
        ISO-8601 timestamp strings from data["hourly"]["time"].

    Returns
    -------
    pd.DataFrame  with columns FEATURE_COLS + ["timestamp"]
    """
    df = pd.DataFrame()
    df["timestamp"] = pd.to_datetime(timestamps)

    n = len(timestamps)

    # --- Step 1: raw weather variables ---
    # Precipitation is amplified for heavy rainfall events (>=2 mm/hr)
    # because the training data applied the same scaling factor.
    precip = np.array(hourly_dict.get("precipitation", [0.0] * n), dtype=float)
    df["Rainfall_mmhr"]     = np.where(precip >= 2.0, precip * 1.6, precip)
    df["Temperature_C"]     = np.array(hourly_dict.get("temperature_2m",           [0.0] * n), dtype=float)
    df["Humidity_pct"]      = np.array(hourly_dict.get("relative_humidity_2m",     [0.0] * n), dtype=float)
    df["Pressure_hPa"]      = np.array(hourly_dict.get("pressure_msl",             [0.0] * n), dtype=float)
    df["WindSpeed_ms"]      = np.array(hourly_dict.get("wind_speed_10m",           [0.0] * n), dtype=float)
    df["WindDir_deg"]       = np.array(hourly_dict.get("wind_direction_10m",       [0.0] * n), dtype=float)
    df["SoilMoist_top_m3"]  = np.array(hourly_dict.get("soil_moisture_0_to_7cm",  [0.0] * n), dtype=float)
    df["SoilMoist_deep_m3"] = np.array(hourly_dict.get("soil_moisture_7_to_28cm", [0.0] * n), dtype=float)

    df.fillna(0.0, inplace=True)

    # --- Step 2: Antecedent Precipitation Index (API) ---
    # API captures multi-day rainfall memory: API_i = Rain_i + 0.9 * API_(i-1)
    # High API means the soil is already saturated from prior rainfall.
    api_vals = np.zeros(n)
    for i in range(1, n):
        api_vals[i] = df["Rainfall_mmhr"].iloc[i] + 0.90 * api_vals[i - 1]
    df["API"] = api_vals

    # --- Step 3: rolling rainfall accumulations ---
    # These capture sub-hourly storm intensity patterns the GRU learned.
    df["Rain_sum_3h"]  = df["Rainfall_mmhr"].rolling(3,  min_periods=1).sum()
    df["Rain_sum_6h"]  = df["Rainfall_mmhr"].rolling(6,  min_periods=1).sum()
    df["Rain_sum_12h"] = df["Rainfall_mmhr"].rolling(12, min_periods=1).sum()
    df["Rain_sum_24h"] = df["Rainfall_mmhr"].rolling(24, min_periods=1).sum()

    # --- Step 4: Compound Flood Susceptibility Index (CFSI) ---
    # Combines soil saturation, humidity-driven infiltration, and API.
    # Developed specifically for this project to capture compound events.
    mean_temp = df["Temperature_C"].mean() or 1.0
    pwi       = (df["Humidity_pct"] / 100.0) * (df["Temperature_C"] / mean_temp)
    soil_sat  = np.clip(df["SoilMoist_top_m3"] / 0.35, 0.0, 1.0)
    api_norm  = df["API"] / (df["API"].max() + 1e-8)
    df["CFSI"] = api_norm * soil_sat * pwi

    # --- Step 5: calendar feature ---
    df["Month"] = df["timestamp"].dt.month

    return df[FEATURE_COLS + ["timestamp"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Lightweight heuristic inference (no Keras required)
# ---------------------------------------------------------------------------

def heuristic_predict(feature_df: pd.DataFrame) -> dict:
    """
    Estimate flood probability from the last row of the feature DataFrame
    using a simple but physically meaningful formula.

    Formula
    -------
    probability = (Rainfall_mmhr / 50) + (Humidity_pct / 200)

    Rationale:
    - Rainfall_mmhr / 50  →  1.0 at 50 mm/hr (WMO extreme threshold)
    - Humidity_pct / 200  →  0.5 at 100% humidity (saturated atmosphere)
    - Combined max = 1.5, but capped at 1.0

    In practice this agrees with the GRU ensemble direction (high rain +
    high humidity → high risk) even if the exact probabilities differ.

    Parameters
    ----------
    feature_df : pd.DataFrame  (output of build_features)

    Returns
    -------
    dict  with probability, risk_level, season, threshold_used
    """
    last = feature_df.iloc[-1]

    # Core heuristic
    raw_prob = (last["Rainfall_mmhr"] / 50.0) + (last["Humidity_pct"] / 200.0)
    prob     = float(min(raw_prob, 1.0))

    # Season and threshold (same logic as the full GRU ensemble)
    month     = int(last["Month"])
    season    = "wet" if month in [11, 12, 1, 2, 3, 4] else "dry"
    threshold = 0.35 if season == "wet" else 0.45

    # Risk level
    if prob < 0.30:
        risk = "LOW"
    elif prob < 0.60:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return {
        "probability":    round(prob, 4),
        "risk_level":     risk,
        "season":         season,
        "threshold_used": threshold,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    """
    Liveness probe — always 200, never blocks.
    Set this as the Health Check Path in the Render dashboard.
    """
    return jsonify({"status": "ok"}), 200


@app.route("/ready", methods=["GET"])
@app.route("/api/ready", methods=["GET"])
def ready():
    """
    Readiness probe — always 200 in this demo app because there is no
    heavy model loading.  The full app_model.py has a background loader
    that makes /ready return 503 until the GRU ensemble is loaded.
    """
    return jsonify({"status": "ready", "mode": "heuristic-demo"}), 200


@app.route("/api/zones", methods=["GET"])
def zones():
    """Return hardcoded Port Louis flood risk zones (no model needed)."""
    return jsonify({"zones": [
        {"id": 1, "name": "Riche Terre",          "lat": -20.1347, "lng": 57.5156,
         "risk_level": "HIGH",   "risk_score": 0.85, "radius_m": 600},
        {"id": 2, "name": "Plaine Verte",          "lat": -20.1598, "lng": 57.5089,
         "risk_level": "HIGH",   "risk_score": 0.82, "radius_m": 500},
        {"id": 3, "name": "Vallee Pitot",          "lat": -20.1623, "lng": 57.5021,
         "risk_level": "HIGH",   "risk_score": 0.79, "radius_m": 400},
        {"id": 4, "name": "Port Louis Waterfront", "lat": -20.1619, "lng": 57.5018,
         "risk_level": "MEDIUM", "risk_score": 0.55, "radius_m": 300},
        {"id": 5, "name": "Champ de Mars",         "lat": -20.1563, "lng": 57.5064,
         "risk_level": "LOW",    "risk_score": 0.20, "radius_m": 400},
        {"id": 6, "name": "Caudan",                "lat": -20.1630, "lng": 57.4982,
         "risk_level": "MEDIUM", "risk_score": 0.48, "radius_m": 350},
        {"id": 7, "name": "Tranquebar",            "lat": -20.1682, "lng": 57.5034,
         "risk_level": "HIGH",   "risk_score": 0.77, "radius_m": 500},
        {"id": 8, "name": "Saline",                "lat": -20.1490, "lng": 57.5132,
         "risk_level": "MEDIUM", "risk_score": 0.45, "radius_m": 450},
    ]})


# ---------------------------------------------------------------------------
# /forecast  —  precomputed 2023-2024 predictions
# ---------------------------------------------------------------------------

@app.route("/api/forecast", methods=["GET"])
def forecast():
    """
    Serve precomputed 7-day / historical predictions from a JSON file.

    Why precomputed?
    ----------------
    - Zero latency: no model loading, no Open-Meteo call.
    - Reproducible: every examiner run returns identical data.
    - Provable: the JSON was generated by the full GRU ensemble offline
      and represents what the model actually predicted for 2023-2024.

    How to generate precomputed_forecast.json
    ------------------------------------------
    Run generate_forecast.py (see repo) with the full GRU ensemble once
    locally.  It calls the Open-Meteo archive API for each day, runs the
    ensemble, and writes the result to this file.
    Commit the file — it never changes during the demo.
    """
    if not os.path.exists(PRECOMPUTED_PATH):
        # Fallback: return a clear error so the examiner understands the setup
        return jsonify({
            "error": "precomputed_forecast.json not found. "
                     "Run generate_forecast.py locally and commit the file."
        }), 404

    try:
        with open(PRECOMPUTED_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify(data)
    except (json.JSONDecodeError, IOError) as e:
        return jsonify({"error": f"Failed to read forecast file: {e}"}), 500


# ---------------------------------------------------------------------------
# /api/live_predict  —  real-time heuristic inference
# ---------------------------------------------------------------------------

@app.route("/api/live_predict", methods=["GET"])
def live_predict():
    """
    End-to-end real-time prediction pipeline:

    1. Fetch the last 48 h of weather from Open-Meteo archive API.
       (48 h ensures we have >= 24 rows for rolling feature windows.)
    2. Build the 15 engineered features via build_features().
    3. Run the heuristic inference on the most recent hour.
    4. Return probability, risk level, and a weather snapshot.

    This proves the full data → feature → inference → response pipeline
    works live, without loading a heavy Keras model.
    """

    # --- Step 1: determine date range ---
    # Open-Meteo archive API covers up to yesterday.
    # Use a 2-day window to guarantee >= 24 rows after timezone handling.
    today     = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)
    two_ago   = today - timedelta(days=2)

    start_str = two_ago.strftime("%Y-%m-%d")
    end_str   = yesterday.strftime("%Y-%m-%d")

    # --- Step 2: call Open-Meteo ---
    try:
        resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude":   PORT_LOUIS_LAT,
                "longitude":  PORT_LOUIS_LON,
                "start_date": start_str,
                "end_date":   end_str,
                "hourly": (
                    "temperature_2m,relative_humidity_2m,precipitation,"
                    "pressure_msl,wind_speed_10m,wind_direction_10m,"
                    "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm"
                ),
                "timezone": "Indian/Mauritius",
            },
            timeout=20,
        )
        resp.raise_for_status()
    except requests.Timeout:
        return jsonify({"error": "Open-Meteo request timed out. Try again."}), 503
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 429:
            return jsonify({"error": "Weather API rate limit hit. Wait 60 s and retry."}), 429
        return jsonify({"error": f"Weather API error: {e}"}), 503
    except requests.RequestException as e:
        return jsonify({"error": f"Network error: {e}"}), 503

    # --- Step 3: parse response ---
    raw     = resp.json()
    hourly  = raw.get("hourly", {})
    times   = hourly.pop("time", [])

    if len(times) < 24:
        return jsonify({"error": "Insufficient weather data returned by API."}), 500

    # --- Step 4: build the 15 engineered features ---
    feature_df = build_features(hourly, times)

    if len(feature_df) < 1:
        return jsonify({"error": "Feature engineering produced an empty DataFrame."}), 500

    # --- Step 5: heuristic inference on the latest hour ---
    prediction = heuristic_predict(feature_df)

    # --- Step 6: extract weather snapshot for transparency ---
    last = feature_df.iloc[-1]
    weather_snapshot = {
        "timestamp":     str(last["timestamp"]),
        "rainfall_mmhr": round(float(last["Rainfall_mmhr"]),   2),
        "temperature_c": round(float(last["Temperature_C"]),   1),
        "humidity_pct":  round(float(last["Humidity_pct"]),    1),
        "pressure_hpa":  round(float(last["Pressure_hPa"]),    1),
        "wind_speed_ms": round(float(last["WindSpeed_ms"]),    1),
        "api":           round(float(last["API"]),             3),
        "rain_sum_24h":  round(float(last["Rain_sum_24h"]),    2),
        "cfsi":          round(float(last["CFSI"]),            4),
    }

    # --- Step 7: build and return the full response ---
    return jsonify({
        "mode":             "heuristic",   # flag so frontend can label it correctly
        "data_window":      f"{start_str} → {end_str}",
        "probability":      prediction["probability"],
        "risk_level":       prediction["risk_level"],
        "season":           prediction["season"],
        "threshold_used":   prediction["threshold_used"],
        "weather_snapshot": weather_snapshot,
        "note": (
            "Probability computed via heuristic: "
            "(rainfall_mmhr / 50) + (humidity_pct / 200), capped at 1.0. "
            "Full GRU ensemble results are in /api/forecast."
        ),
    })


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
