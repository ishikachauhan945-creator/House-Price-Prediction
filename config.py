"""Configuration, styling constants, and USD->INR conversion settings."""

import matplotlib as plt

plt.use('Agg')  # Use non-interactive backend (no tkinter warnings)

# -----------------------------------------------
# CURRENCY CONVERSION
# -----------------------------------------------
USD_TO_INR = 83.0  # Assuming 1 USD = Rs 83.0
CURRENCY_SYMBOL = "Rs"

# -----------------------------------------------
# PATHS
# -----------------------------------------------
DATA_PATH = "data/house_prices_dataset.csv"
OUTPUT_DIR = "output"

# -----------------------------------------------
# FEATURES
# -----------------------------------------------
FEATURES = ["square_feet", "num_rooms", "age", "distance_to_city(km)"]
TARGET = "price"

# -----------------------------------------------
# STYLE CONFIGURATION
# -----------------------------------------------
PALETTE = ["#4361EE", "#3A0CA3", "#7209B7", "#F72585", "#4CC9F0"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})
