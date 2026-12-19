
import sys
import __main__
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from api.logging_config import setup_logging

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.features import FeatureBuilder

__main__.FeatureBuilder = FeatureBuilder

MODEL_PATH = BASE_DIR / "models" / "eta_pipeline.joblib"
model = joblib.load(MODEL_PATH)

# FastAPI application
app = FastAPI(
    title="Zomato Order Intelligence API",
    description="API for delivery-time prediction",
    version="1.0.0"
)

# Structured logging
logger = setup_logging()
logger.info("Zomato Order Intelligence API started")


class OrderInput(BaseModel):
    order_ts: str
    restaurant_id: int
    distance_km: float = Field(ge=0)
    order_value_inr: float = Field(ge=0)
    items: int = Field(ge=1)
    city: str
    weather: str
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)


@app.get("/")
def home():
    return {
        "message": "Zomato Order Intelligence API is running",
        "model": "XGBoost ETA Regression"
    }


@app.get("/health")
def health():
    logger.info("Health check requested")
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict/eta")
def predict_eta(order: OrderInput):

    logger.info(
        "ETA prediction requested",
        extra={
            "event_data": {
                "restaurant_id": order.restaurant_id
            }
        }
    )

    order_data = pd.DataFrame([order.model_dump()])

    # Run the complete saved preprocessing and prediction pipeline
    prediction = model.predict(order_data)[0]

    logger.info(
        "ETA prediction completed",
        extra={
            "event_data": {
                "predicted_delivery_time_minutes": round(
                    float(prediction), 2
                )
            }
        }
    )

    return {
        "predicted_delivery_time_minutes": round(
            float(prediction), 2
        )
    }
