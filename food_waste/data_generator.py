"""Synthetic data generator for a canteen / hostel / restaurant."""
import numpy as np
import pandas as pd

from .config import DATA_PATH, FOOD_TYPES, RANDOM_STATE, WEATHER_TYPES

# Average food consumed per person (kg) for each food type
PER_PERSON_KG = {"Rice": 0.15, "Dal": 0.10, "Vegetables": 0.12, "Bread": 0.08, "Dessert": 0.05}


def generate_dataset(n_days: int = 730, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    rows = []

    for date in dates:
        is_weekend = int(date.dayofweek >= 5)
        is_holiday = int(rng.random() < 0.04)
        special_event = int(rng.random() < 0.06)
        weather = rng.choice(WEATHER_TYPES, p=[0.5, 0.3, 0.2])
        temperature = float(np.clip(
            rng.normal(28 + 8 * np.sin((date.month - 3) / 12 * 2 * np.pi), 4), 5, 45))

        expected = 300 - 80 * is_weekend - 100 * is_holiday + 60 * special_event
        expected = max(int(expected + rng.normal(0, 15)), 50)

        # Actual footfall deviates from expectation (rain / heat reduce it)
        actual = expected * (1 - 0.12 * (weather == "Rainy") - 0.05 * (temperature > 38))
        actual = max(actual + rng.normal(0, 20), 20)

        for food in FOOD_TYPES:
            per_person = PER_PERSON_KG[food]
            prepared = expected * per_person * rng.uniform(1.05, 1.35)
            consumed = actual * per_person
            spoilage = max(temperature - 30, 0) * 0.02 * (food in ("Vegetables", "Dessert"))
            wastage = max(prepared - consumed, 0) + spoilage + rng.normal(0, 0.3)

            rows.append({
                "date": date.date(),
                "day_of_week": date.dayofweek,
                "month": date.month,
                "is_weekend": is_weekend,
                "is_holiday": is_holiday,
                "special_event": special_event,
                "weather": weather,
                "temperature_c": round(temperature, 1),
                "expected_footfall": expected,
                "food_type": food,
                "quantity_prepared_kg": round(prepared, 2),
                "wastage_kg": round(max(wastage, 0), 2),
            })

    return pd.DataFrame(rows)


def save_dataset(path=DATA_PATH, **kwargs) -> pd.DataFrame:
    df = generate_dataset(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df