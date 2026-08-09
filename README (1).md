# House Price Prediction System 🏠

A machine learning system that predicts house prices based on property features, comparing multiple regression models and providing detailed performance analysis, feature importance, and visualizations.

**Contributors:** Ishika Chauhan, Sakshi Adhikari, Harsh Aggarwal, Nishant Gupta

**Tech Stack:** Python, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

## Project Objectives

1. Develop and compare multiple regression models (Linear, Ridge, Lasso, Random Forest, Gradient Boosting) to predict house prices based on property features, evaluating performance using R², MAE, and RMSE metrics.
2. Analyze feature importance and relationships to identify key drivers of house pricing — including square footage, property age, and location proximity — using correlation analysis and permutation importance techniques.

## Features

- Data cleaning and preprocessing (removes invalid/negative price entries)
- USD → INR currency conversion
- Multiple regression models trained and compared: Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting
- 5-fold cross-validation for robust performance estimates
- Feature importance analysis (Random Forest built-in + permutation importance)
- Partial dependence plots showing each feature's effect on price
- Correlation heatmaps and price interaction heatmaps
- Demo price predictions with 90% confidence intervals

## Project Structure

```
house-price-prediction/
├── config.py            # Settings, paths, styling constants
├── data_manager.py       # Data loading, cleaning, preprocessing
├── models.py             # Model definitions, training, evaluation
├── predictor.py           # Price prediction function
├── visualizations.py      # All plotting/visualization functions
├── run.py                 # Main execution script
├── data/                  # Dataset folder (not included — see Setup)
└── output/                 # Generated plots (created automatically)
```

## Models Compared

| Model | Type |
|---|---|
| Linear Regression | Linear |
| Ridge (α=1) | Linear (regularized) |
| Lasso (α=1) | Linear (regularized) |
| Random Forest | Ensemble (tree-based) |
| Gradient Boosting | Ensemble (tree-based) |

## Results

On the test set, the **Linear Regression** model performed best:

| Metric | Value |
|---|---|
| R² Score | 0.9551 |
| MAE | ~₹13.5 Lakhs |
| RMSE | ~₹16.8 Lakhs |

**Key feature importance (Random Forest):**
- Square footage — strongest predictor (~60% importance)
- Distance to city — second strongest (~19% importance)
- Number of rooms — moderate importance (~11%)
- Property age — moderate importance (~10%)

Square footage showed the strongest positive correlation with price (r = 0.751), while distance to city and age showed negative correlation, as expected.

## Setup

1. Place your dataset as a CSV file with columns: `square_feet, num_rooms, age, distance_to_city(km), price`
2. Update `DATA_PATH` in `config.py` to point to your dataset location.
3. Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

```bash
python run.py
```

This runs the full pipeline: loads and cleans data, trains all 5 models, generates 7 visualization plots (saved to `output/`), and prints demo predictions for sample houses.
