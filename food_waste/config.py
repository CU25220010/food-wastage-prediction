"""Central configuration: paths, feature lists and constants."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "food_waste_data.csv"
MODEL_PATH = BASE_DIR / "models" / "waste_model.joblib"
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
TARGET = "wastage_kg"

NUMERIC_FEATURES = [
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "special_event",
    "temperature_c",
    "expected_footfall",
    "quantity_prepared_kg",
]
CATEGORICAL_FEATURES = ["weather", "food_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FOOD_TYPES = ["Rice", "Dal", "Vegetables", "Bread", "Dessert"]
WEATHER_TYPES = ["Sunny", "Cloudy", "Rainy"]