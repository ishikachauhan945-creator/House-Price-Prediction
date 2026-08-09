"""Comprehensive visualization suite for house price analysis."""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from config import PALETTE, FEATURES, OUTPUT_DIR, CURRENCY_SYMBOL


def save_plot(name):
    """Helper to save and close figure with proper path handling."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(OUTPUT_DIR, name)
    plt.savefig(filepath, bbox_inches="tight", dpi=130)
    plt.close()
    print(f"Saved: {filepath}")


def plot_distributions_and_correlations(df):
    """Plot 1: Feature distributions and price relationships."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Feature Distributions & Relationship with House Price (INR)",
                  fontsize=15, fontweight="bold", y=1.01)

    for i, feat in enumerate(FEATURES):
        ax = axes[0, i]
        ax.hist(df[feat], bins=40, color=PALETTE[i], alpha=0.85,
                edgecolor="white", linewidth=0.4)
        ax.set_title(f"{feat}\nDistribution", fontweight="bold")
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
        ax.axvline(df[feat].mean(), color="black", ls="--", lw=1.2,
                   label=f"Mean={df[feat].mean():.1f}")
        ax.legend(fontsize=8)

        ax2 = axes[1, i]
        sample = df.sample(n=min(1500, len(df)), random_state=42)
        price_lakhs = sample["price"] / 100000

        ax2.scatter(sample[feat], price_lakhs, c=price_lakhs,
                    cmap="plasma", alpha=0.4, s=12)
        z = np.polyfit(df[feat], df["price"] / 100000, 1)
        p = np.poly1d(z)
        xs = np.linspace(df[feat].min(), df[feat].max(), 200)
        ax2.plot(xs, p(xs), color="red", lw=2, label="Trend")

        corr = df[feat].corr(df["price"])
        ax2.set_title(f"vs Price (r = {corr:.3f})", fontweight="bold")
        ax2.set_xlabel(feat)
        ax2.set_ylabel(f"Price ({CURRENCY_SYMBOL} Lakhs)")
        ax2.legend(fontsize=8)

    plt.tight_layout()
    save_plot("plot1_distributions_correlations.png")
    print("Plot 1: Distributions & Correlations")


def plot_correlation_heatmap(df):
    """Plot 2: Correlation heatmap."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr_matrix = df.corr()

    sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5,
                annot_kws={"size": 10, "weight": "bold"},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    save_plot("plot2_correlation_heatmap.png")
    print("Plot 2: Correlation Heatmap")


def plot_feature_importance(results, X_test, y_test):
    """Plot 3: Feature importance comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Random Forest built-in importance
    rf_model = results["Random Forest"]["model"]
    fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    colors_bar = [PALETTE[FEATURES.index(f)] for f in fi.index]
    fi.plot(kind="barh", ax=axes[0], color=colors_bar, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Random Forest - Feature Importance", fontweight="bold")
    axes[0].set_xlabel("Importance Score")

    for bar, val in zip(axes[0].patches, fi.values):
        axes[0].text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                     f"{val:.4f}", va="center", fontsize=9)

    # Permutation importance (Gradient Boosting)
    gb_model = results["Gradient Boosting"]["model"]
    perm = permutation_importance(gb_model, X_test.values, y_test,
                                   n_repeats=20, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({
        "feature": FEATURES,
        "mean": perm.importances_mean,
        "std": perm.importances_std
    }).sort_values("mean")

    colors_perm = [PALETTE[FEATURES.index(f)] for f in perm_df["feature"]]
    axes[1].barh(perm_df["feature"], perm_df["mean"], xerr=perm_df["std"],
                color=colors_perm, edgecolor="white", linewidth=0.5, capsize=4)
    axes[1].set_title("Gradient Boosting - Permutation Importance", fontweight="bold")
    axes[1].set_xlabel("Mean Decrease in R2")

    plt.tight_layout()
    save_plot("plot3_feature_importance.png")
    print("Plot 3: Feature Importance")


def plot_model_comparison(results):
    """Plot 4: Model performance comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    names = list(results.keys())

    maes = [results[n]["mae"] / 100000 for n in names]
    rmses = [results[n]["rmse"] / 100000 for n in names]
    r2s = [results[n]["r2"] for n in names]

    x = np.arange(len(names))
    clrs = [PALETTE[i % len(PALETTE)] for i in range(len(names))]

    plots_config = [
        (maes, "Mean Absolute Error (MAE)", f"MAE ({CURRENCY_SYMBOL} Lakhs)"),
        (rmses, "Root Mean Squared Error (RMSE)", f"RMSE ({CURRENCY_SYMBOL} Lakhs)"),
        (r2s, "R2 Score", "R2")
    ]

    for ax, vals, title, ylabel in zip(axes, *zip(*plots_config)):
        bars = ax.bar(x, vals, color=clrs, edgecolor="white", linewidth=0.5, width=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
        ax.set_ylabel(ylabel)

        for bar, val in zip(bars, vals):
            fmt = f"{val:,.1f}" if ylabel != "R2" else f"{val:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    fmt, ha="center", va="bottom", fontsize=8, fontweight="bold")

        best_idx = np.argmin(vals) if ylabel != "R2" else np.argmax(vals)
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.5)

    plt.suptitle("Model Comparison - All Regression Models (INR)",
                  fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_plot("plot4_model_comparison.png")
    print("Plot 4: Model Comparison")


def plot_prediction_analysis(best_name, best_result, y_test):
    """Plot 5: Actual vs Predicted and Residuals."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Best Model: {best_name} - Prediction Analysis (INR)",
                  fontsize=14, fontweight="bold")

    preds = best_result["preds"]
    residuals = y_test.values - preds

    axes[0].scatter(y_test / 100000, preds / 100000, alpha=0.25, s=10, color=PALETTE[0])
    mn, mx = y_test.min() / 100000, y_test.max() / 100000
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect Prediction")
    axes[0].set_xlabel(f"Actual Price ({CURRENCY_SYMBOL} Lakhs)")
    axes[0].set_ylabel(f"Predicted Price ({CURRENCY_SYMBOL} Lakhs)")
    axes[0].set_title("Actual vs Predicted")
    axes[0].legend()
    axes[0].text(0.05, 0.92, f"R2 = {best_result['r2']:.4f}",
                transform=axes[0].transAxes, fontsize=10, fontweight="bold", color=PALETTE[2])

    axes[1].hist(residuals / 100000, bins=50, color=PALETTE[1], alpha=0.8,
                edgecolor="white", linewidth=0.3)
    axes[1].axvline(0, color="red", ls="--", lw=2)
    axes[1].set_xlabel(f"Residual ({CURRENCY_SYMBOL} Lakhs)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residual Distribution\nMean={residuals.mean():,.0f} "
                      f"Std={residuals.std()/100000:.2f}L")

    axes[2].scatter(preds / 100000, residuals / 100000, alpha=0.25, s=10, color=PALETTE[4])
    axes[2].axhline(0, color="red", ls="--", lw=2)
    axes[2].set_xlabel(f"Predicted Price ({CURRENCY_SYMBOL} Lakhs)")
    axes[2].set_ylabel(f"Residual ({CURRENCY_SYMBOL} Lakhs)")
    axes[2].set_title("Residuals vs Predicted\n(Homoscedasticity Check)")

    plt.tight_layout()
    save_plot("plot5_prediction_analysis.png")
    print("Plot 5: Prediction Analysis")


def plot_partial_dependence(results, X_train, X):
    """Plot 6: Partial dependence plots."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Partial Dependence Plots - Impact of Each Feature on Price (INR)",
                  fontsize=13, fontweight="bold")

    base_vals = {f: X_train[f].mean() for f in FEATURES}
    gb_model = results["Gradient Boosting"]["model"]

    for i, feat in enumerate(FEATURES):
        grid = np.linspace(X[feat].quantile(0.01), X[feat].quantile(0.99), 100)
        X_pdp = pd.DataFrame({f: [base_vals[f]] * 100 for f in FEATURES})
        X_pdp[feat] = grid
        preds_pdp = gb_model.predict(X_pdp.values)

        axes[i].plot(grid, preds_pdp / 100000, color=PALETTE[i], lw=2.5)
        axes[i].fill_between(grid, preds_pdp / 100000, alpha=0.15, color=PALETTE[i])
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel(f"Predicted Price ({CURRENCY_SYMBOL} Lakhs)")
        axes[i].set_title(f"Effect of\n{feat}", fontweight="bold")
        axes[i].axvline(base_vals[feat], color="grey", ls=":", lw=1.5, label="Mean")
        axes[i].legend(fontsize=8)

    plt.tight_layout()
    save_plot("plot6_partial_dependence.png")
    print("Plot 6: Partial Dependence Plots")


def plot_price_heatmaps(df):
    """Plot 7: Price segment heatmaps."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Price Heatmaps - Interaction of Top Feature Pairs (INR Lakhs)",
                  fontweight="bold", fontsize=13)

    pairs = [("square_feet", "num_rooms"), ("square_feet", "distance_to_city(km)")]

    for ax, (fx, fy) in zip(axes, pairs):
        xb = pd.cut(df[fx], bins=12)
        yb = pd.cut(df[fy], bins=8)
        pivot = df.groupby([yb, xb], observed=True)["price"].mean().unstack() / 100000

        sns.heatmap(pivot, cmap="RdYlGn", ax=ax, fmt=".1f",
                    cbar_kws={"label": f"Avg Price ({CURRENCY_SYMBOL} Lakhs)"},
                    linewidths=0.0)
        ax.set_title(f"{fx} x {fy}", fontweight="bold")
        ax.set_xlabel(fx)
        ax.set_ylabel(fy)
        ax.set_xticklabels([t.get_text()[:6] for t in ax.get_xticklabels()],
                           rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([t.get_text()[:6] for t in ax.get_yticklabels()],
                           rotation=0, fontsize=7)

    plt.tight_layout()
    save_plot("plot7_price_heatmaps.png")
    print("Plot 7: Price Interaction Heatmaps")


def generate_all_plots(df, results, best_name, best_result, X_train, X_test, y_test, X):
    """Generate all visualization plots."""
    print("\nGenerating feature analysis charts...")
    plot_distributions_and_correlations(df)
    plot_correlation_heatmap(df)
    plot_feature_importance(results, X_test, y_test)
    plot_model_comparison(results)
    plot_prediction_analysis(best_name, best_result, y_test)
    plot_partial_dependence(results, X_train, X)
    plot_price_heatmaps(df)
    print("\n" + "=" * 60)
    print(" ALL PLOTS SAVED SUCCESSFULLY")
    print("=" * 60)
