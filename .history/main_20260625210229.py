# These are your imports — tools you're borrowing from other libraries
from fastapi import FastAPI, HTTPException
# FastAPI → the framework that creates your API
# HTTPException → lets you send proper error messages when something goes wrong

from pydantic import BaseModel
# BaseModel → the parent class your data shape classes will inherit from

from typing import List
# List → lets you say "I expect a list of things" in Pydantic

import pickle
# pickle → reads/writes Python objects to files (.pkl files)

import numpy as np
# numpy → converts your data into the array format sklearn expects

from datetime import datetime
# datetime → for adding timestamps to your responses

import os
# os → for checking if a file exists (os.path.exists)
from database import init_db, save_prediction, get_stats, get_recent, clear_all

# ── CREATE THE APP ──────────────────────────────────────────
app = FastAPI(title="UEBA Threat Detection API", version="1.0")
# This one line creates your entire API application.
# Think of it as opening your restaurant — nothing is served yet,
# but the restaurant exists. Everything else adds menu items.


# ── LOAD MODEL ONCE ─────────────────────────────────────────
MODEL_PATH = "baseline_isolation_forest.pkl"
# Just a variable holding the filename — makes it easy to change later

model = None
# Start with None — means "no model loaded yet"

if os.path.exists(MODEL_PATH):
    # os.path.exists checks: "does this file actually exist on disk?"
    with open(MODEL_PATH, "rb") as f:
        # "rb" means "read binary" — pkl files are binary, not plain text
        model = pickle.load(f)
        # pickle.load rebuilds the trained model object from the file
    print("✅ Model loaded successfully")
else:
    print("⚠️ Model file not found")
# After this block: model is either a trained IsolationForest object, or None

# Add this line right after the model loading block
init_db()

# ── IN-MEMORY HISTORY ───────────────────────────────────────
prediction_history = []
# A simple Python list that stores every prediction made.
# Lives in RAM — gone when server restarts.
# We replace this with SQLite in Day 4-5.


# ── DATA SHAPES (Pydantic) ──────────────────────────────────
class ConnectionData(BaseModel):
    # This class defines what a VALID incoming request looks like.
    # Anyone sending data to /predict MUST match this shape.
    dur: float       # duration in seconds — must be decimal
    sbytes: int      # source bytes — must be whole number
    dbytes: int      # destination bytes — must be whole number
    sload: float     # source load — must be decimal
    dload: float     # destination load — must be decimal

    class Config:
        json_schema_extra = {
            "example": {
                "dur": 45.2, "sbytes": 850000, "dbytes": 200,
                "sload": 72000.0, "dload": 18.0
            }
        }
        # This just adds example data to the auto-generated docs page
        # so you don't have to type test values manually every time


class PredictionResponse(BaseModel):
    # This defines what your API sends BACK after scoring
    risk_score: float    # 0-100, higher = more suspicious
    threat_level: str    # "LOW", "MEDIUM", "HIGH", or "CRITICAL"
    is_anomaly: bool     # true or false
    timestamp: str       # when the prediction was made


class BatchRequest(BaseModel):
    # For when you want to score MANY connections at once
    connections: List[ConnectionData]
    # List[ConnectionData] means: "a list where every item must be a ConnectionData"


# ── SCORING FUNCTION ────────────────────────────────────────
def score_single_connection(connection: ConnectionData) -> PredictionResponse:
    # This function does the actual ML work.
    # We put it here separately so both /predict and /predict/batch
    # can call it — no copy-pasting the same logic twice.

    features = np.array([[
        connection.dur,
        connection.sbytes,
        connection.dbytes,
        connection.sload,
        connection.dload
    ]])
    # np.array([[...]]) creates a 2D array with shape (1, 5)
    # The double brackets [[ ]] are important — sklearn expects
    # rows × columns format, so 1 connection = 1 row, 5 features = 5 columns

    raw_score = model.decision_function(features)[0]
    # decision_function returns an array, [0] gets the first (only) value
    # Typical range: -0.5 (very anomalous) to +0.5 (very normal)
    # Lower = more suspicious = higher risk

    prediction = model.predict(features)[0]
    # Returns 1 (normal) or -1 (anomaly) — Isolation Forest convention
    # -1 means "this is an outlier from normal behavior"

    risk_score = float((0.5 - raw_score) * 100)
    # This converts the raw score to 0-100:
    # raw_score = 0.5 (very normal) → risk = (0.5 - 0.5) × 100 = 0
    # raw_score = -0.5 (very anomalous) → risk = (0.5 - (-0.5)) × 100 = 100
    # So: lower raw score = higher risk score. Makes intuitive sense.

    risk_score = max(0, min(100, risk_score))
    # Clamp: ensures score never goes below 0 or above 100
    # Even if the math gives -5 or 105, this forces it into range

    if risk_score >= 80:   level = "CRITICAL"
    elif risk_score >= 60: level = "HIGH"
    elif risk_score >= 40: level = "MEDIUM"
    else:                  level = "LOW"
    # Simple bucketing — turns the number into a human-readable label

    return PredictionResponse(
        risk_score=round(risk_score, 2),  # round to 2 decimal places
        threat_level=level,
        is_anomaly=bool(prediction == -1),  # True if model said anomaly
        timestamp=datetime.now().isoformat()  # current time as text
    )


# ── ENDPOINTS ───────────────────────────────────────────────
@app.get("/")
def home():
    # @app.get("/") means: when someone visits http://localhost:8000/
    # run the function below and return its result as JSON
    return {
        "service": "UEBA Threat Detection API",
        "model_loaded": model is not None,
        "status": "running"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(connection: ConnectionData):
    # @app.post means this endpoint receives data (POST request)
    # connection: ConnectionData → FastAPI automatically:
    #   1. Reads the incoming JSON
    #   2. Validates it against ConnectionData shape
    #   3. Gives you a clean ConnectionData object if valid
    #   4. Rejects with an error if invalid — before this function runs

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        # 503 = "Service Unavailable" — standard HTTP status code for this situation
        # If model didn't load, we can't score anything — tell the caller clearly

    result = score_single_connection(connection)
    prediction_history.append(result.dict())
    # .dict() converts the Pydantic object to a plain Python dictionary
    # so it can be stored in the list
    return result


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest):
    # Same as /predict but for multiple connections at once
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = [score_single_connection(c) for c in batch.connections]
    # List comprehension: for each connection in the batch, score it
    # Results is now a list of PredictionResponse objects

    for r in results:
        prediction_history.append(r.dict())

    threats = sum(1 for r in results if r.is_anomaly)
    # Count how many came back as anomalies

    return {
        "total_processed": len(results),
        "threats_detected": threats,
        "results": results
    }


@app.get("/stats")
def stats():
    # Called by your dashboard to populate KPI cards
    if not prediction_history:
        return {"total_scored": 0, "threats_detected": 0, "avg_risk_score": 0}

    total   = len(prediction_history)
    threats = sum(1 for p in prediction_history if p["is_anomaly"])
    avg     = sum(p["risk_score"] for p in prediction_history) / total

    return {
        "total_scored":    total,
        "threats_detected": threats,
        "threat_rate_pct": round(threats / total * 100, 2),
        "avg_risk_score":  round(avg, 2)
    }


@app.get("/history")
def history(limit: int = 50):
    # ?limit=50 is a query parameter
    # visiting /history?limit=10 gives you the last 10 predictions
    # the "= 50" part means 50 is the default if you don't specify
    recent = prediction_history[-limit:]
    # [-limit:] means "take the last N items from the list"
    return {"count": len(recent), "predictions": recent}