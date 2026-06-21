"""Train a RandomForestRegressor on the provided food waste dataset.

Usage: run this script after placing `food_waste_data.csv` in the same folder.
The trained pipeline (preprocessor + model) will be saved as `saved_model.pkl`.
"""
from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "food_waste_data.csv"
MODEL_PATH = SCRIPT_DIR / "saved_model.pkl"


def validate_dataset(df: pd.DataFrame) -> None:
    required = [
        "meal",
        "students_served",
        "food_prepared",
        "food_wasted",
        "attendance",
        "weather",
        "event_day",
        "day_of_week",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def build_pipeline() -> Pipeline:
    categorical_features = ["meal", "weather", "day_of_week"]
    numeric_features = ["students_served", "food_prepared", "attendance", "event_day"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="passthrough",
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipeline


def main() -> int:
    print("Loading dataset from:", DATA_PATH)
    if not DATA_PATH.exists():
        print("Error: food_waste_data.csv not found. Place the dataset in:", DATA_PATH)
        return 2

    df = pd.read_csv(DATA_PATH)
    try:
        validate_dataset(df)
    except ValueError as exc:
        print("Dataset validation error:", exc)
        return 3

    # Simple cleaning: drop rows with missing target or essential fields
    df = df.dropna(subset=["food_wasted"])  # target required
    df = df.fillna({"meal": "Unknown", "weather": "Unknown", "day_of_week": "Unknown", "event_day": 0})

    X = df[["meal", "students_served", "food_prepared", "attendance", "weather", "event_day", "day_of_week"]]
    y = df["food_wasted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline()
    print("Training RandomForestRegressor pipeline...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    print(f"Training complete. MAE={mae:.3f}, MSE={mse:.3f}")

    # Save pipeline (includes preprocessor and model)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained pipeline to: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
