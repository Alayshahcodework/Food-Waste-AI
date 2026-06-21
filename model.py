"""Model wrapper that loads the trained pipeline and exposes a prediction function."""
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "saved_model.pkl"


try:
    _PIPELINE = joblib.load(MODEL_PATH)
except FileNotFoundError:
    _PIPELINE = None


def _ensure_model_loaded() -> None:
    if _PIPELINE is None:
        raise FileNotFoundError("Model file not found. Train the model first.")


def _validate_input(data: Dict[str, Any]) -> Dict[str, Any]:
    required = [
        "meal",
        "students_served",
        "food_prepared",
        "attendance",
        "weather",
        "event_day",
        "day_of_week",
    ]
    for field in required:
        if field not in data:
            raise ValueError(f"{field} field is required")

    # Type checks and conversions
    students_served = int(data["students_served"])
    food_prepared = int(data["food_prepared"])
    attendance = int(data["attendance"])

    if students_served < 0:
        raise ValueError("students_served must be non-negative")
    if food_prepared < 0:
        raise ValueError("food_prepared must be non-negative")
    if attendance < 0:
        raise ValueError("attendance must be non-negative")

    # event_day may be bool or int-like
    ev = data["event_day"]
    if isinstance(ev, bool):
        event_day = int(ev)
    else:
        event_day = int(ev)

    return {
        "meal": str(data["meal"]),
        "students_served": students_served,
        "food_prepared": food_prepared,
        "attendance": attendance,
        "weather": str(data["weather"]),
        "event_day": event_day,
        "day_of_week": str(data["day_of_week"]),
    }


def predict_food_waste(data: Dict[str, Any]) -> Dict[str, Any]:
    """Predict food waste and return advisory information.

    Returns a structure with predicted_food_waste, risk_level, recommendation,
    human_review_required and a note.
    """
    _ensure_model_loaded()
    payload = _validate_input(data)

    df = pd.DataFrame([payload])

    # Pipeline returns continuous value(s)
    pred = _PIPELINE.predict(df)
    try:
        predicted = float(np.round(pred[0], 2))
    except Exception:
        predicted = float(pred)

    # Interpret risk level
    if predicted <= 20:
        risk = "Low"
        recommendation = "Current waste levels appear manageable."
        human_review = False
    elif 21 <= predicted <= 50:
        risk = "Medium"
        recommendation = "Monitor waste levels and consider small adjustments."
        human_review = True
    else:
        risk = "High"
        recommendation = "Significant waste is predicted. Review preparation quantities and student consumption patterns."
        human_review = True

    return {
        "predicted_food_waste": predicted,
        "risk_level": risk,
        "recommendation": recommendation,
        "human_review_required": human_review,
        "note": "Recommendations are advisory only. Final decisions should be made by cafeteria staff.",
    }
