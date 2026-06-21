"""
Placeholder utility for dataset generation instructions and schema.

This file intentionally does NOT generate or populate any dataset.
It documents the expected CSV schema and provides guidance for
future data collection and synthetic data generation if desired.

Expected CSV filename: food_waste_data.csv

Schema (columns and types):
- meal: str (e.g., "Pizza", "Sandwich")
- students_served: int (total number of students served that meal)
- food_prepared: int (amount of food prepared, in standardized units)
- food_wasted: int (amount of food wasted, target variable)
- attendance: int (total student attendance that day)
- weather: str (e.g., "Sunny", "Rainy", "Snow")
- event_day: bool or int (True/1 for special events, False/0 otherwise)
- day_of_week: str (e.g., "Monday", "Tuesday")

Notes and guidance:
- Use consistent units for `food_prepared` and `food_wasted` (e.g., kilograms).
- Record `event_day` as a boolean flag indicating school events (sports day, assembly).
- Capture `weather` from reliable local sources; group rare weather types into "Other".
- Ensure `students_served` and `attendance` are non-negative integers.
- Collect data over many days (ideally many months) to capture weekly/seasonal patterns.

Privacy and ethics:
- Do not include personally identifiable information.
- Use aggregated counts only.

How to create a dataset (example steps):
1. Export daily cafeteria logs to CSV with the schema above.
2. Validate and clean data (remove impossible values, fill or remove NaNs).
3. Save as `food_waste_data.csv` in the same folder as the training script.

If you need a synthetic generator for development, implement a separate script
that draws realistic distributions for each column; keep synthetic data
clearly labeled and isolated from production datasets.

"""

from typing import Dict


def dataset_schema() -> Dict[str, str]:
    """Return the expected dataset schema as a mapping of column->type description."""
    return {
        "meal": "str",
        "students_served": "int",
        "food_prepared": "int",
        "food_wasted": "int",
        "attendance": "int",
        "weather": "str",
        "event_day": "bool",
        "day_of_week": "str",
    }


if __name__ == "__main__":
    print("This file documents the expected dataset schema and does not produce data.")
    print("Schema:", dataset_schema())
