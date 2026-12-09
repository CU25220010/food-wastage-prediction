"""Command-line interface for the Food Wastage Prediction System."""
import argparse

from food_waste.config import FOOD_TYPES, WEATHER_TYPES
from food_waste.data_generator import save_dataset
from food_waste.predict import predict_wastage
from food_waste.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Food Wastage Prediction System")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("generate", help="Generate synthetic dataset")
    sub.add_parser("train", help="Train the model and show metrics")

    p = sub.add_parser("predict", help="Predict wastage for one food item")
    p.add_argument("--day-of-week", type=int, required=True, help="0=Mon ... 6=Sun")
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--holiday", type=int, default=0, choices=[0, 1])
    p.add_argument("--event", type=int, default=0, choices=[0, 1])
    p.add_argument("--weather", choices=WEATHER_TYPES, default="Sunny")
    p.add_argument("--temperature", type=float, default=30.0)
    p.add_argument("--footfall", type=int, required=True, help="Expected number of people")
    p.add_argument("--food", choices=FOOD_TYPES, required=True)
    p.add_argument("--prepared", type=float, required=True, help="Quantity prepared (kg)")

    args = parser.parse_args()

    if args.command == "generate":
        df = save_dataset()
        print(f"Dataset saved with {len(df)} rows -> data/food_waste_data.csv")
    elif args.command == "train":
        for name, value in train().items():
            print(f"{name}: {value:.3f}")
        print("Model saved -> models/waste_model.joblib")
    else:
        result = predict_wastage({
            "day_of_week": args.day_of_week,
            "month": args.month,
            "is_weekend": int(args.day_of_week >= 5),
            "is_holiday": args.holiday,
            "special_event": args.event,
            "temperature_c": args.temperature,
            "expected_footfall": args.footfall,
            "quantity_prepared_kg": args.prepared,
            "weather": args.weather,
            "food_type": args.food,
        })
        print(f"Predicted wastage: {result:.2f} kg "
              f"({result / args.prepared * 100:.1f}% of prepared food)")


if __name__ == "__main__":
    main()