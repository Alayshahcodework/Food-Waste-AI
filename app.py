"""Flask API exposing prediction endpoints for food waste forecasting."""
from pathlib import Path
from typing import Any, Dict
from flask import Flask, request, jsonify
from flask_cors import CORS
import model as model_module


app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def index() -> Any:
    return jsonify({"status": "running"}), 200


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"healthy": True}), 200


def _bad_request(msg: str, status: int = 400):
    return jsonify({"error": msg}), status


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    if not request.is_json:
        return _bad_request("Request body must be JSON", 415)

    payload: Dict[str, Any] = request.get_json()

    # Basic presence check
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
        if field not in payload:
            return _bad_request(f"{field} field is required", 400)

    # Type and value validation
    try:
        # Ensure numeric fields are ints and non-negative
        for n in ["students_served", "food_prepared", "attendance"]:
            v = int(payload[n])
            if v < 0:
                return _bad_request(f"{n} must be non-negative", 400)

        # event_day accepts booleans or 0/1
        ev = payload["event_day"]
        if not isinstance(ev, (bool, int)):
            return _bad_request("event_day must be boolean or 0/1", 400)
    except (TypeError, ValueError):
        return _bad_request("Numeric fields must be integers", 400)

    # Call model
    try:
        result = model_module.predict_food_waste(payload)
        return jsonify(result), 200
    except FileNotFoundError as exc:
        return _bad_request(str(exc), 500)
    except ValueError as exc:
        return _bad_request(str(exc), 400)
    except Exception as exc:
        return _bad_request("Internal server error: " + str(exc), 500)


if __name__ == "__main__":
    # Run on localhost for development. In production use a proper WSGI server.
    app.run(host="0.0.0.0", port=5000, debug=False)
