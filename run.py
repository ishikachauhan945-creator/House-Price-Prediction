#!/usr/bin/env python3
"""Main execution script for House Price Prediction."""

import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend before any other imports

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from data_manager import load_and_convert_data, prepare_train_test_split
from models import get_models, train_and_evaluate
from visualizations import generate_all_plots
from predictor import predict_price


def run_demo_predictions(best_name, results, scaler):
    """Run demo predictions with sample houses."""
    print("\n" + "=" * 60)
    print(" DEMO PREDICTIONS (INR)")
    print("=" * 60)

    demo_houses = [
        {"square_feet": 2000, "num_rooms": 4, "age": 10, "distance_km": 5,
         "label": "New suburban home"},
        {"square_feet": 1200, "num_rooms": 2, "age": 60, "distance_km": 25,
         "label": "Old rural house"},
        {"square_feet": 3500, "num_rooms": 7, "age": 5, "distance_km": 2,
         "label": "Large modern city home"},
        {"square_feet": 900, "num_rooms": 2, "age": 80, "distance_km": 28,
         "label": "Old small house"},
    ]

    print(f"\nUsing best model: {best_name}\n")
    print(f"  {'House':<28} {'Predicted (INR)':>18} {'90% Confidence Interval':>35}")
    print("  " + "-" * 85)

    for h in demo_houses:
        r = predict_price(h["square_feet"], h["num_rooms"], h["age"],
                          h["distance_km"], best_name, results, scaler)

        pred_lakhs = r['predicted_price_inr'] / 100000
        low_lakhs = r['low_90_inr'] / 100000
        high_lakhs = r['high_90_inr'] / 100000

        price_str = f"Rs {r['predicted_price_inr']:,.0f} ({pred_lakhs:.2f}L)"
        ci_str = f"[Rs {r['low_90_inr']:,.0f} - Rs {r['high_90_inr']:,.0f}] ({low_lakhs:.1f}L-{high_lakhs:.1f}L)"

        print(f"  {h['label']:<28} {price_str:>20} {ci_str:>35}")

    print(f"\nAll done! Check output folder for plots.")
    return results


def main():
    """Main execution pipeline."""
    # 1. Load and convert data (USD->INR happens here)
    df, X, y = load_and_convert_data()

    # 2. Prepare train/test split
    X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler = prepare_train_test_split(X, y)

    # 3. Train models
    models = get_models()
    results, best_name = train_and_evaluate(models, X_train, X_test, y_train, y_test, X_train_s, X_test_s)

    # 4. Generate visualizations (all in INR)
    best_result = results[best_name]
    generate_all_plots(df, results, best_name, best_result, X_train, X_test, y_test, X)

    # 5. Demo predictions
    run_demo_predictions(best_name, results, scaler)

    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    return results, scaler, best_name


if __name__ == "__main__":
    results, scaler, best_name = main()
