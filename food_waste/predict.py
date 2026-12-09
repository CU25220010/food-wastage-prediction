"""Load the trained model and predict food wastage."""
import joblib
import pandas as pd

from .config import FEATURES, MODEL_PATH


def predict_wastage(inputs: dict, model_path=MODEL_PATH) -> float:
    """Predict wastage (kg) for a single food item on a given day."""
    missing = [f for f in FEATURES if f not in inputs]
    if missing:
        raise ValueError(f"Missing input features: {missing}")
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python main.py train")

    model = joblib.load(model_path)
    row = pd.DataFrame([inputs])[FEATURES]
    return float(max(model.predict(row)[0], 0))