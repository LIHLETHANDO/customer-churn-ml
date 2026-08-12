"""FastAPI churn prediction API."""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

try:
    from predict import ChurnPredictor
    from schemas import CustomerInput, PredictionOutput, HealthCheck
except ImportError:
    from api.predict import ChurnPredictor
    from api.schemas import CustomerInput, PredictionOutput, HealthCheck

MODEL_DIR = Path(__file__).parent.parent / "models"

predictor: ChurnPredictor | None = None


def get_predictor():
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = ChurnPredictor(MODEL_DIR)
    predictor.load()
    yield
    predictor = None


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn probability using trained ML models.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=HealthCheck)
async def root():
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict(customer: CustomerInput):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([customer.model_dump()])
    result = predictor.predict(df)
    row = result.iloc[0]

    return {
        "churn_prediction": bool(row["churn_prediction"]),
        "churn_probability": float(row["churn_probability"]),
        "risk_level": row["risk_level"],
    }


@app.post("/predict/batch")
async def predict_batch(customers: list[CustomerInput]):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(customers) > 1000:
        raise HTTPException(status_code=400, detail="Batch size exceeds 1000")

    df = pd.DataFrame([c.model_dump() for c in customers])
    results = predictor.predict(df)

    return {
        "predictions": results.to_dict(orient="records"),
        "count": len(results),
    }
