"""Data loading, cleaning, currency conversion, and preprocessing."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import DATA_PATH, FEATURES, TARGET, USD_TO_INR


def load_and_convert_data():
    """
    Load dataset, remove negative prices, convert USD->INR,
    and return DataFrame with cleaned data.
    """
    print("=" * 60)
    print(" HOUSE PRICE PREDICTION SYSTEM (INR Edition)")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Remove negative prices
    neg_count = (df[TARGET] < 0).sum()
    df = df[df[TARGET] >= 0].reset_index(drop=True)
    print(f"Removed {neg_count} rows with negative prices -> {len(df):,} rows remain")

    # --- CRITICAL: CONVERT USD TO INR ---
    df[TARGET] = df[TARGET] * USD_TO_INR
    print(f"Converted prices to INR (rate: 1 USD = Rs {USD_TO_INR})")

    # Display statistics
    X = df[FEATURES]
    y = df[TARGET]

    print(f"\n{'Feature':<25} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
    print("-" * 70)
    for col in FEATURES:
        print(f"  {col:<23} {X[col].min():>12.1f} {X[col].max():>12.1f} "
              f"{X[col].mean():>12.1f} {X[col].std():>12.1f}")

    print(f"\n  {'price (INR)':<23} {y.min():>12,.0f} {y.max():>12,.0f} "
          f"{y.mean():>12,.0f} {y.std():>12,.0f}")

    return df, X, y


def prepare_train_test_split(X, y, test_size=0.20, random_state=42):
    """Split data and create scaler (fitted on training data only)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"\nTrain: {len(X_train):,} | Test: {len(X_test):,} (80/20 split)")

    return X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler
