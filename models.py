"""Model definitions, training, and evaluation metrics."""

import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_models():
    """Return dictionary of initialized models."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1)": Ridge(alpha=1.0),
        "Lasso (alpha=1)": Lasso(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
        ),
    }


def is_linear_model(name):
    """Check if model requires scaled features."""
    return name in ["Linear Regression", "Ridge (alpha=1)", "Lasso (alpha=1)"]


def train_and_evaluate(models, X_train, X_test, y_train, y_test, X_train_s, X_test_s):
    """
    Train all models, evaluate on test set, return results dict.
    """
    results = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print("\n" + "=" * 70)
    print(" MODEL PERFORMANCE (Test Set)")
    print("=" * 70)
    print(f"{'Model':<25} {'MAE (Rs)':>12} {'RMSE (Rs)':>12} {'R2':>8} {'CV-R2':>10}")
    print("-" * 75)

    for name, model in models.items():
        # Use scaled data for linear models, raw for trees
        Xtr = X_train_s if is_linear_model(name) else X_train.values
        Xte = X_test_s if is_linear_model(name) else X_test.values

        model.fit(Xtr, y_train)
        preds = model.predict(Xte)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        cv = cross_val_score(model, Xtr, y_train, cv=kf, scoring="r2").mean()

        results[name] = {
            "model": model,
            "preds": preds,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "cv_r2": cv,
            "is_linear": is_linear_model(name)
        }

        print(f"  {name:<23} {mae:>12,.0f} {rmse:>12,.0f} {r2:>8.4f} {cv:>10.4f}")

    # Determine best model
    best_name = max(results, key=lambda k: results[k]["r2"])
    print(f"\nBest model: {best_name} (R2 = {results[best_name]['r2']:.4f})")

    return results, best_name
