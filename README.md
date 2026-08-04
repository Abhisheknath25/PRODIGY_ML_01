<div align="center">

# 🏠 House Price Predictor

### PRODIGY\_ML\_01 — Internship Task 1

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**A Linear Regression model that predicts house sale prices using the Ames Housing Dataset.**  
Built with Streamlit, Plotly, and scikit-learn — featuring a beautiful dark-themed interactive UI.

**🌐 Live Demo → [https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Live Demo](#-live-demo)
- [How to Use the Web App](#-how-to-use-the-web-app)
- [API Reference (Python)](#-api-reference-python)
- [Run Locally](#-run-locally)
- [Project Structure](#-project-structure)
- [Model Details](#-model-details)
- [Dataset](#-dataset)

---

## 🔍 Overview

This project implements a **Linear Regression** model to predict residential house prices based on key property features. It was built as **Task 1** of the Prodigy ML Internship.

The original script has been enhanced into a full-stack web application featuring:
- Real-time price prediction with an interactive UI
- 6 house features as inputs (up from the original 3)
- Interactive Plotly charts for model analysis
- Model performance metrics (R², RMSE, MAE)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎛️ Live Sliders | Adjust house features in real time and see the predicted price update instantly |
| 💰 Price Prediction | Estimated sale price with a ±10% confidence range |
| 📊 Feature Importance | Bar chart showing which features impact price the most |
| 📈 Actual vs Predicted | Scatter plot comparing model predictions to real sale prices |
| 📉 Residuals Chart | Histogram of prediction errors to assess model quality |
| 🏆 Model Metrics | R² Score, RMSE, and MAE displayed in styled metric cards |
| 💡 Price Insights | Educational tips explaining what drives house prices |

---

## 🌐 Live Demo

The app is deployed and accessible at:

> **[https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

No installation required — open the link in any browser.

---

## 🖥️ How to Use the Web App

### Step 1 — Open the App
Visit the live link above or run locally (see [Run Locally](#-run-locally)).

### Step 2 — Enter House Features (Sidebar)
Use the sliders in the **left sidebar** to configure the house you want to price:

| Slider | Description | Typical Range |
|--------|-------------|---------------|
| 🏗️ **Living Area (sq ft)** | Above-ground interior living space | 500 – 4,000 sq ft |
| 🏚️ **Basement Area (sq ft)** | Total finished basement area | 0 – 3,000 sq ft |
| 📅 **Year Built** | Year the house was originally constructed | 1872 – 2010 |
| 🛏️ **Bedrooms** | Number of bedrooms above ground | 1 – 8 |
| 🚿 **Full Bathrooms** | Number of full bathrooms | 1 – 4 |
| 🚗 **Garage Capacity** | How many cars the garage can hold | 0 – 4 |

### Step 3 — Read the Prediction
The **Estimated Sale Price** card (center of the page) updates instantly as you move any slider.

```
✨ ESTIMATED SALE PRICE
        $212,450
Confidence range: $191,205 – $233,695
```

- The **main price** is the model's point estimate
- The **confidence range** shows a ±10% band around the prediction

### Step 4 — Explore the Charts

Scroll down to view three interactive charts:

#### 📊 Feature Importance
Shows which features have the strongest influence on price. A longer pink bar means the feature pushes prices up significantly.

#### 📈 Actual vs Predicted Prices
Each dot represents a house from the test set. Dots close to the **dashed purple line** indicate accurate predictions.

#### 📉 Residuals Distribution
Shows how far off the model's predictions are. A bell curve centered at **zero** means the model is unbiased.

### Tips
- Move the **Living Area** slider — it has the biggest single effect on price
- Try setting **Year Built** to 2005+ to see how newer homes are priced
- Setting **Garage Capacity** to 0 noticeably reduces predicted price

---

## 🔌 API Reference (Python)

While this is a Streamlit app (not a REST API), the prediction logic is fully modular in [`model.py`](model.py). You can import and use it directly in your own Python scripts.

### Installation

```bash
pip install -r requirements.txt
```

### Import the Module

```python
from model import load_and_train, predict_price, get_feature_defaults, get_feature_ranges
```

---

### `load_and_train()`

Loads `train.csv`, trains the Linear Regression model, and returns everything needed for prediction and visualization.

**Returns:** `(model, scaler, stats)`

| Return Value | Type | Description |
|---|---|---|
| `model` | `LinearRegression` | Trained scikit-learn model |
| `scaler` | `StandardScaler` | Fitted feature scaler |
| `stats` | `dict` | Metrics and chart data (see below) |

**`stats` dictionary keys:**

| Key | Type | Description |
|---|---|---|
| `r2` | `float` | R² score on test set |
| `rmse` | `float` | Root Mean Squared Error (in $) |
| `mae` | `float` | Mean Absolute Error (in $) |
| `y_test` | `np.ndarray` | Actual sale prices (test set) |
| `y_pred` | `np.ndarray` | Predicted sale prices (test set) |
| `residuals` | `np.ndarray` | Prediction errors (actual − predicted) |
| `feature_importance` | `pd.DataFrame` | Feature names and their coefficients |
| `df` | `pd.DataFrame` | The full training DataFrame |

**Example:**

```python
import streamlit as st
from model import load_and_train

model, scaler, stats = load_and_train()

print(f"R² Score : {stats['r2']:.4f}")
print(f"RMSE     : ${stats['rmse']:,.0f}")
print(f"MAE      : ${stats['mae']:,.0f}")
```

---

### `predict_price(model, scaler, input_dict)`

Predicts the sale price for a house given its features.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `model` | `LinearRegression` | Trained model from `load_and_train()` |
| `scaler` | `StandardScaler` | Fitted scaler from `load_and_train()` |
| `input_dict` | `dict` | House feature values (see keys below) |

**`input_dict` keys:**

| Key | Type | Description | Example |
|---|---|---|---|
| `GrLivArea` | `int` | Above-ground living area in sq ft | `1500` |
| `BedroomAbvGr` | `int` | Number of bedrooms | `3` |
| `FullBath` | `int` | Number of full bathrooms | `2` |
| `TotalBsmtSF` | `int` | Total basement area in sq ft | `800` |
| `YearBuilt` | `int` | Year the house was built | `1995` |
| `GarageCars` | `int` | Garage capacity in cars | `2` |

**Returns:** `float` — Predicted sale price in USD

**Example:**

```python
from model import load_and_train, predict_price

model, scaler, stats = load_and_train()

house = {
    "GrLivArea":    1800,   # 1,800 sq ft living area
    "BedroomAbvGr": 3,      # 3 bedrooms
    "FullBath":     2,      # 2 full bathrooms
    "TotalBsmtSF":  900,    # 900 sq ft basement
    "YearBuilt":    2001,   # built in 2001
    "GarageCars":   2,      # 2-car garage
}

price = predict_price(model, scaler, house)
print(f"Estimated Price: ${price:,.0f}")
# Output: Estimated Price: $198,450
```

---

### `get_feature_defaults(df)`

Returns the median value for each feature column as a dictionary.  
Useful for pre-filling a form or setting default slider values.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `df` | `pd.DataFrame` | The DataFrame from `stats["df"]` |

**Returns:** `dict` — `{feature_name: median_value, ...}`

**Example:**

```python
from model import load_and_train, get_feature_defaults

_, _, stats = load_and_train()
defaults = get_feature_defaults(stats["df"])

print(defaults)
# {'GrLivArea': 1464.0, 'BedroomAbvGr': 3.0, 'FullBath': 2.0,
#  'TotalBsmtSF': 991.0, 'YearBuilt': 1973.0, 'GarageCars': 2.0}
```

---

### `get_feature_ranges(df)`

Returns the 1st percentile, 99th percentile, and median for each feature.  
Useful for configuring slider min/max bounds in a UI.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `df` | `pd.DataFrame` | The DataFrame from `stats["df"]` |

**Returns:** `dict` — `{feature_name: {"min": ..., "max": ..., "median": ...}, ...}`

**Example:**

```python
from model import load_and_train, get_feature_ranges

_, _, stats = load_and_train()
ranges = get_feature_ranges(stats["df"])

for feature, bounds in ranges.items():
    print(f"{feature}: {bounds['min']:.0f} – {bounds['max']:.0f} (median: {bounds['median']:.0f})")
```

**Output:**
```
GrLivArea:    438 – 3,228  (median: 1,464)
BedroomAbvGr: 1   – 6      (median: 3)
FullBath:     1   – 3      (median: 2)
TotalBsmtSF:  0   – 2,153  (median: 991)
YearBuilt:    1900 – 2009  (median: 1973)
GarageCars:   0   – 3      (median: 2)
```

---

### Full Usage Example

```python
from model import load_and_train, predict_price, get_feature_defaults, get_feature_ranges

# 1. Train model
model, scaler, stats = load_and_train()

# 2. Get default values and ranges
defaults = get_feature_defaults(stats["df"])
ranges   = get_feature_ranges(stats["df"])

# 3. Predict price for a custom house
house = {
    "GrLivArea":    2200,
    "BedroomAbvGr": 4,
    "FullBath":     3,
    "TotalBsmtSF":  1100,
    "YearBuilt":    2005,
    "GarageCars":   2,
}

price = predict_price(model, scaler, house)

print(f"Predicted Price : ${price:,.0f}")
print(f"Low Estimate    : ${price * 0.90:,.0f}")
print(f"High Estimate   : ${price * 1.10:,.0f}")
print(f"\nModel R²  : {stats['r2']:.4f}")
print(f"Model RMSE: ${stats['rmse']:,.0f}")
print(f"Model MAE : ${stats['mae']:,.0f}")
```

---

## 💻 Run Locally

### Prerequisites
- Python 3.9+
- Git

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/Abhisheknath25/PRODIGY_ML_01.git
cd PRODIGY_ML_01

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📁 Project Structure

```
PRODIGY_ML_01/
│
├── app.py                  # Streamlit web application (UI + charts)
├── model.py                # ML model: training, prediction, utilities
├── train.csv               # Ames Housing Dataset (1,460 houses)
├── requirements.txt        # Python dependencies
│
├── .streamlit/
│   └── config.toml         # Custom dark theme configuration
│
├── Figure_1_ML.png         # Original static plot: Predicted vs Actual
├── Figure_2_ML.png         # Original static plot: Residuals
├── Figure_3_ML.png         # Original static plot: Feature coefficients
│
└── ML_Task_01.py           # Original bare Python script (legacy)
```

---

## 🤖 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression |
| Library | scikit-learn |
| Features | 6 |
| Target | `log1p(SalePrice)` → inverse-transformed to USD |
| Preprocessing | `StandardScaler` (zero mean, unit variance) |
| Train/Test Split | 80% / 20% (random_state=42) |
| R² Score | ~0.79 |

### Features Used

| Feature | Description |
|---------|-------------|
| `GrLivArea` | Above-ground living area (sq ft) |
| `BedroomAbvGr` | Number of bedrooms above ground |
| `FullBath` | Number of full bathrooms |
| `TotalBsmtSF` | Total basement area (sq ft) |
| `YearBuilt` | Original construction year |
| `GarageCars` | Garage capacity (number of cars) |

### Why log-transform the target?

House prices are right-skewed (a few mansions distort the distribution). Applying `log1p(SalePrice)` makes the target more normally distributed, which improves Linear Regression performance. Predictions are converted back to USD using `expm1()`.

---

## 📊 Dataset

- **Name:** Ames Housing Dataset
- **Source:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Size:** 1,460 training examples, 81 features (6 used in this model)
- **Target:** `SalePrice` — the sale price of the house in USD

---

## 👤 Author

**Abhisheknath25**  
Prodigy InfoTech ML Internship — Task 1

---

<div align="center">

⭐ **Star this repo if you found it useful!** ⭐

**Live App → [https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

</div>
