from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pickle
import numpy as np
from datetime import datetime
import os
from database import init_db, save_prediction, get_stats, get_recent, clear_all

init_db()  # creates the table once when server starts

# ─────────────────────────────────────────────
# Create the app — this is your "server" object.
# Everything else attaches to this.
# ─────────────────────────────────────────────
app = FastAPI(title="UEBA Threat Detection API", version="1.0")

# ─────────────────────────────────────────────
# Load the model ONCE, when the file first runs.
# This stays in memory for as long as the server runs.
# ─────────────────────────────────────────────
MODEL_PATH = "baseline_isolation_forest.pkl"
model = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully")
else:
    print("⚠️ Model file not found — predictions will fail until you add it")

# ─────────────────────────────────────────────
# This in-memory list stores every prediction made.
# It resets if the server restarts (fixed in Day 4-5 with SQLite).
# ─────────────────────────────────────────────
prediction_history = []

# ─────────────────────────────────────────────
# Pydantic models define the SHAPE of data
# going in and out of your API.
# ─────────────────────────────────────────────

class ConnectionData(BaseModel):
    """What a single network connection looks like when sent to us"""
    dur: float       # connection duration in seconds
    sbytes: int       # bytes sent from source
    dbytes: int       # bytes received at destination
    sload: float      # source load (bits/sec)
    dload: float      # destination load (bits/sec)

    class Config:
        json_schema_extra = {
            "example": {
                "dur": 45.2, "sbytes": 850000, "dbytes": 200,
                "sload": 72000.0, "dload": 18.0
            }
        }


class PredictionResponse(BaseModel):
    """What we send back after scoring one connection"""
    risk_score: float
    threat_level: str
    is_anomaly: bool
    timestamp: str


class BatchRequest(BaseModel):
    """For scoring many connections in one request"""
    connections: List[ConnectionData]


# ─────────────────────────────────────────────
# This function does the actual scoring.
# Both /predict and /predict/batch will call this
# so we don't repeat the same logic twice (DRY principle).
# ─────────────────────────────────────────────

def score_single_connection(connection: ConnectionData) -> PredictionResponse:
    # Convert the 5 input numbers into the array shape sklearn expects:
    # one row, 5 columns — exactly how the model was trained.
    features = np.array([[
        connection.dur,
        connection.sbytes,
        connection.dbytes,
        connection.sload,
        connection.dload
    ]])

    # decision_function gives a raw anomaly score.
    # Lower (more negative) = more anomalous.
    raw_score = model.decision_function(features)[0]

    # predict gives 1 (normal) or -1 (anomaly) directly.
    prediction = model.predict(features)[0]

    # Convert the raw score into a friendly 0-100 scale.
    # Raw scores typically range roughly -0.5 to 0.5,
    # so this stretches that into a percentage-like number.
    risk_score = float((0.5 - raw_score) * 100)
    risk_score = max(0, min(100, risk_score))  # clamp so it never goes outside 0-100

    # Bucket the numeric score into a human-readable label
    if risk_score >= 80:
        level = "CRITICAL"
    elif risk_score >= 60:
        level = "HIGH"
    elif risk_score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    return PredictionResponse(
        risk_score=round(risk_score, 2),
        threat_level=level,
        is_anomaly=bool(prediction == -1),
        timestamp=datetime.now().isoformat()
    )


# ─────────────────────────────────────────────
# ENDPOINTS — the "rooms" of your API
# ─────────────────────────────────────────────

@app.get("/")
def home():
    """Quick check that the server is alive and the model loaded"""
    return {
        "service": "UEBA Threat Detection API",
        "model_loaded": model is not None,
        "status": "running"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(connection: ConnectionData):
    """Score ONE network connection"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = score_single_connection(connection)
    prediction_history.append(result.dict())   # save to history
    return result


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest):
    """Score MANY connections in a single request — more efficient for bulk data"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    results = [score_single_connection(c) for c in batch.connections]
    for r in results:
        prediction_history.append(r.dict())
    threats = sum(1 for r in results if r.is_anomaly)
    return {"total_processed": len(results), "threats_detected": threats, "results": results}


@app.get("/stats")
def stats():
    """Summary numbers for dashboard KPI cards"""
    if not prediction_history:
        return {"total_scored": 0, "threats_detected": 0, "avg_risk_score": 0}
    total = len(prediction_history)
    threats = sum(1 for p in prediction_history if p["is_anomaly"])
    avg = sum(p["risk_score"] for p in prediction_history) / total
    return {
        "total_scored": total,
        "threats_detected": threats,
        "threat_rate_pct": round(threats / total * 100, 2),
        "avg_risk_score": round(avg, 2)
    }


@app.get("/history")
def history(limit: int = 50):
    """Recent predictions for the dashboard's live feed.
    ?limit=50 is a query parameter — try /history?limit=5"""
    recent = prediction_history[-limit:]
    return {"count": len(recent), "predictions": recent}