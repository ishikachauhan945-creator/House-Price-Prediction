"""Prediction functions."""

import pandas as pd
import numpy as np
from config import CURRENCY_SYMBOL, FEATURES


def predict_price(square_feet, num_rooms, age, distance_km,
                   model_name, results, scaler):
    """
    Predict house price for given attributes.

    Returns dict with predicted price in INR and confidence band.
    """
    if model_name not in results:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(results.keys())}")

    info = results[model_name]

    # Create DataFrame with proper column names (fixes sklearn warning)
    inp = pd.DataFrame([[square_feet, num_rooms, age, distance_km]],
                        columns=FEATURES)

    if info["is_linear"]:
        inp = scaler.transform(inp)

    pred = info["model"].predict(inp)[0]

    # Ensure non-negative price
    pred = max(0, pred)

    # Calculate 90% confidence interval from residual std
    residual_std = np.std(info["preds"] - info["preds"].mean())
    lo = max(0, pred - 1.645 * residual_std)
    hi = pred + 1.645 * residual_std

    return {
        "model": model_name,
        "predicted_price_inr": round(pred, 2),
        "predicted_price_lakhs": round(pred / 100000, 2),
        "low_90_inr": round(lo, 2),
        "high_90_inr": round(hi, 2),
        "range_width_inr": round(hi - lo, 2),
        "inputs": {
            "square_feet": square_feet,
            "num_rooms": num_rooms,
            "age": age,
            "distance_km": distance_km
        }
    }
