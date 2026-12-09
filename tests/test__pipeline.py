import pytest

from food_waste.data_generator import generate_dataset, save_dataset
from food_waste.predict import predict_wastage
from food_waste.train import train


def test_dataset_shape_and_no_negative_waste():
    df = generate_dataset(n_days=30)
    assert len(df) == 30 * 5
    assert (df["wastage_kg"] >= 0).all()


def test_train_and_predict(tmp_path):
    data_path = tmp_path / "data.csv"
    model_path = tmp_path / "model.joblib"
    save_dataset(path=data_path, n_days=200)
    metrics = train(data_path=data_path, model_path=model_path)
    assert metrics["R2"] > 0.5

    sample = {
        "day_of_week": 2, "month": 6, "is_weekend": 0, "is_holiday": 0,
        "special_event": 0, "temperature_c": 32.0, "expected_footfall": 300,
        "quantity_prepared_kg": 50.0, "weather": "Sunny", "food_type": "Rice",
    }
    assert predict_wastage(sample, model_path=model_path) >= 0


def test_missing_feature_raises(tmp_path):
    with pytest.raises(ValueError):
        predict_wastage({"month": 1}, model_path=tmp_path / "m.joblib")