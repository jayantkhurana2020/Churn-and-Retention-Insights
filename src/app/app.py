"""
FastAPI backend for the churn retention dashboard.
Endpoints:
- GET /customers  -> filter scored_customers.csv by country, risk_tier, local_risk_tier, limit
- POST /score     -> accept feature dict (or list) and return churn probability + tiers
- GET /top_risky   -> return top N risky customers per country

This implementation expects artifacts/logreg_pipeline.joblib and
artifacts/scored_customers.csv to exist. For quick local testing, you can
pass --use_local_csv to the Streamlit app which will read CSV directly.
"""

import os
import time
import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import joblib
import pandas as pd
from pathlib import Path
import numpy as np

app = FastAPI(title="Churn Retention API")
ARTIFACTS_DIR = Path("../artifacts")
PIPE_PATH = ARTIFACTS_DIR / "logreg_pipeline.joblib"
SCORED_PATH = ARTIFACTS_DIR / "scored_customers.csv"
start_time = time.time()

# Load resources at startup
model = None
scored_df = None

class ScoreRequest(BaseModel):
    features: Dict[str, Any]

class BatchScoreRequest(BaseModel):
    features: List[Dict[str, Any]]

@app.on_event("startup")
def load_artifacts():
    global model, scored_df
    if PIPE_PATH.exists():
        # --- STARTUP CHECK ---
        try:
            mod_time = os.path.getmtime(PIPE_PATH)
            print("\n--- STARTUP CHECK ---")
            print(f"Attempting to load model from: {PIPE_PATH}")
            print(f"Model file last modified on: {datetime.datetime.fromtimestamp(mod_time)}")
            print("--- END STARTUP CHECK ---\n")
        except Exception as e:
            print(f"Could not check model file time: {e}")
        # --- END STARTUP CHECK ---
        model = joblib.load(PIPE_PATH)
    else:
        model = None
        print("\n--- STARTUP WARNING ---")
        print(f"Model file not found at: {PIPE_PATH}")
        print("--- END STARTUP WARNING ---\n")

    if SCORED_PATH.exists():
        scored_df = pd.read_csv(SCORED_PATH)
    else:
        scored_df = None

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scored_loaded": scored_df is not None,
        "model_name": getattr(model, "name", None),
        "model_version": getattr(model, "version", None),
        "data_rows": len(scored_df) if scored_df is not None else None,
        "uptime_seconds": time.time() - start_time,
        "environment": os.getenv("ENV", "development"),
        "timestamp": datetime.utcnow().isoformat()
    }
@app.get("/customers")
def list_customers(country: Optional[str] = None, risk: Optional[str] = None, local_risk: Optional[str] = None, limit: int = 100):
    """Return customers filtered by country and risk tiers.
    Query params:
    - country: e.g. IN, US
    - risk: global risk_tier: Low|Medium|High
    - local_risk: local_risk_tier: Low|Medium|High
    - limit: number of rows
    """
    if scored_df is None:
        raise HTTPException(status_code=500, detail="scored_customers.csv not found on server")
    df = scored_df.copy()
    if country:
        df = df[df["country"] == country]
    if risk:
        df = df[df["risk_tier"] == risk]
    if local_risk:
        df = df[df["local_risk_tier"] == local_risk]
    # return top by churn_probability
    df = df.sort_values("churn_probability", ascending=False).head(limit)
    return df.to_dict(orient="records")

@app.get("/scored_customers")
def get_scored_customers():
    if scored_df is None:
        raise HTTPException(status_code=500, detail="scored_customers.csv not loaded")
    return scored_df.to_dict(orient="records")

@app.get("/top_risky")
def top_risky_per_country(n: int = 10):
    if scored_df is None:
        raise HTTPException(status_code=500, detail="scored_customers.csv not found on server")
    df = scored_df.copy()
    top = df.sort_values("churn_probability", ascending=False).groupby("country").head(n)
    return top.to_dict(orient="records")

MODEL_FEATURES = [
    'orders',
    'days_since_first_order',
    'days_since_last_order',
    'vouchers_used',
    'is_newsletter_subscriber',
    'country',
    'preferred_dow',
    'preferred_hour',
    'checkout_starts_14d',
    'time_to_first_available_slot_min',
    'push_open_14d',
    'days_since_last_strong_intent',
    'payment_failures_90d',
    'discount_exposed_14d',
    'provider_profile_views_14d',
    'slot_checks_14d',
    'distance_km',
    'bookings_life',
    'review_reads_14d',
    'recent_intent_without_booking',
    'days_since_last_visit',
    'median_price_viewed_14d',
    'persona',
    'wa_reply_14d',
    'tenure_days',
    'days_since_last_booking',
    'email_open_14d',
    'views_14d',
    'cancel_count_90d',
    'no_show_count_180d',
    'discount_redeemed_14d',
    'gross_rev',
    'category',
    'slot_availability_match_rate',
    'avg_provider_rating_viewed_14d',
    'city'
]

@app.post("/score")
def score_single(req: ScoreRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="model pipeline not loaded")

    X = pd.DataFrame([req.features])

    # Ensure columns are in the correct order
    for col in MODEL_FEATURES:
        if col not in X.columns:
            X[col] = 0
    X = X[MODEL_FEATURES]

    # This first try-except block is for prediction errors (400)
    try:
        proba = float(model.predict_proba(X)[:, 1][0])
    except Exception as e:
        print(f"Scoring error: {e}")
        raise HTTPException(status_code=400, detail=f"scoring error: {e}")

    result = {"churn_probability": proba}

    # This second block will catch the 500 error during tiering
    try:
        if scored_df is not None:
            full = scored_df["churn_probability"].values
            
            # This is the most likely place for the error
            low_thr = float(np.quantile(full, 0.33))
            high_thr = float(np.quantile(full, 0.66))

            if proba <= low_thr:
                result["risk_tier"] = "Low"
            elif proba <= high_thr:
                result["risk_tier"] = "Medium"
            else:
                result["risk_tier"] = "High"
        
        return result

    except Exception as e:
        # This will catch the error and report it
        print(f"!!! CRITICAL ERROR DURING TIER CALCULATION: {e}")
        raise HTTPException(status_code=500, detail=f"Error during tier calculation: {e}")

@app.post("/score_batch")
def score_batch(req: BatchScoreRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="model pipeline not loaded")
    X = pd.DataFrame(req.features)
    try:
        probas = model.predict_proba(X)[:, 1].tolist()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"scoring error: {e}")
    return {"probas": probas}