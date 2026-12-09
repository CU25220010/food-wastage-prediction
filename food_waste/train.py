"""Model training and evaluation."""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (CATEGORICAL_FEATURES, DATA_PATH, FEATURES, MODEL_PATH,
                     NUMERIC_FEATURES, RANDOM_STATE, REPORT_DIR, TARGET)


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = RandomForestRegressor(n_estimators=200, max_depth=14,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("prep", preprocess), ("model", model)])


def _save_importance_plot(pipe: Pipeline) -> None:
    names = pipe.named_steps["prep"].get_feature_names_out()
    importances = pipe.named_steps["model"].feature_importances_
    order = np.argsort(importances)[-10:]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(names)[order], importances[order], color="#2e7d32")
    plt.title("Top Features Affecting Food Wastage")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close()


def train(data_path=DATA_PATH, model_path=MODEL_PATH) -> dict:
    df = pd.read_csv(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred)),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    _save_importance_plot(pipe)
    return metrics