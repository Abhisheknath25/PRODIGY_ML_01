<div align="center">

# 🏠 House Price Predictor

### PRODIGY\_ML\_01 — Internship Task 1

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

**A Linear Regression model that predicts house sale prices using the Ames Housing Dataset.**  
Comes with a **Streamlit web app** for interactive predictions and a **FastAPI REST API** for programmatic access.

**🌐 Live Web App → [https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How to Use the Web App](#-how-to-use-the-web-app)
- [REST API Endpoints](#-rest-api-endpoints)
  - [Run the API locally](#run-the-api-locally)
  - [GET /](#get-)
  - [GET /health](#get-health)
  - [GET /features](#get-features)
  - [POST /predict](#post-predict-)
  - [GET /model/metrics](#get-modelmetrics)
  - [GET /model/retrain](#get-modelretrain)
- [Run Locally](#-run-locally)
- [Project Structure](#-project-structure)
- [Model Details](#-model-details)
- [Dataset](#-dataset)

---

## 🔍 Overview

This project implements a **Linear Regression** model to predict residential house prices based on 6 key property features. Built as **Task 1** of the Prodigy ML Internship.

| Component | Technology | Purpose |
|-----------|-----------|---------|
| ML Model | scikit-learn | Linear Regression trained on Ames Housing data |
| Web App | Streamlit | Interactive UI with live price prediction |
| REST API | FastAPI | HTTP endpoints for programmatic access |
| Charts | Plotly | Feature importance, Actual vs Predicted, Residuals |

---

## 🖥️ How to Use the Web App

Visit the live app: **[https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

### Step 1 — Adjust the Sliders (Left Sidebar)

| Slider | What it means | Typical Range |
|--------|--------------|---------------|
| 🏗️ Living Area (sq ft) | Above-ground interior living space | 500 – 4,000 |
| 🏚️ Basement Area (sq ft) | Total basement area | 0 – 2,500 |
| 📅 Year Built | Year of original construction | 1900 – 2010 |
| 🛏️ Bedrooms | Bedrooms above ground | 1 – 8 |
| 🚿 Full Bathrooms | Full bathrooms | 1 – 4 |
| 🚗 Garage Capacity | Cars the garage can hold | 0 – 4 |

### Step 2 — Read the Prediction Card

```
✨ ESTIMATED SALE PRICE
       $198,450
Confidence range: $178,605 – $218,295
```

The price updates **instantly** as you move any slider.

### Step 3 — Explore the Charts

Scroll down to see three interactive charts:
- **Feature Importance** — which inputs drive price the most
- **Actual vs Predicted** — scatter plot of model accuracy on test data
- **Residuals Distribution** — histogram of prediction errors

---

## 🔌 REST API Endpoints

The project includes a **FastAPI** REST API (`api.py`) that exposes the model as HTTP endpoints — useful for integrating predictions into your own apps, scripts, or tools.

### Run the API locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start the API server
python api.py
```

The API will be live at: `http://localhost:8000`

Interactive Swagger docs: **http://localhost:8000/docs**  
ReDoc documentation: **http://localhost:8000/redoc**

---

### `GET /`

Returns a welcome message and a list of all available endpoints.

**Request**
```bash
curl http://localhost:8000/
```

**Response**
```json
{
  "message": "🏠 House Price Prediction API",
  "version": "1.0.0",
  "docs": "/docs",
  "streamlit": "https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/",
  "endpoints": {
    "GET  /health":        "Health check",
    "GET  /features":      "Feature info and valid ranges",
    "POST /predict":       "Predict house price",
    "GET  /model/metrics": "Model performance metrics",
    "GET  /model/retrain": "Retrain model on fresh data"
  }
}
```

---

### `GET /health`

Check if the API is running and the model is loaded.

**Request**
```bash
curl http://localhost:8000/health
```

**Response**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "api_version": "1.0.0"
}
```

---

### `GET /features`

Returns metadata about each input feature — including valid min/max ranges and median defaults. Use this to validate user input before calling `/predict`.

**Request**
```bash
curl http://localhost:8000/features
```

**Response**
```json
{
  "features": {
    "GrLivArea": {
      "label": "Above Ground Living Area",
      "unit": "sq ft",
      "min": 438,
      "max": 3228,
      "median": 1464
    },
    "BedroomAbvGr": {
      "label": "Bedrooms Above Ground",
      "unit": "count",
      "min": 1,
      "max": 6,
      "median": 3
    },
    "FullBath": {
      "label": "Full Bathrooms",
      "unit": "count",
      "min": 1,
      "max": 3,
      "median": 2
    },
    "TotalBsmtSF": {
      "label": "Total Basement Area",
      "unit": "sq ft",
      "min": 0,
      "max": 2153,
      "median": 991
    },
    "YearBuilt": {
      "label": "Year Built",
      "unit": "year",
      "min": 1900,
      "max": 2010,
      "median": 1973
    },
    "GarageCars": {
      "label": "Garage Capacity",
      "unit": "cars",
      "min": 0,
      "max": 4,
      "median": 2
    }
  },
  "total_features": 6
}
```

---

### `POST /predict` ⭐

**The main endpoint.** Send house features as JSON and receive a predicted sale price.

**Request Body**

| Field | Type | Required | Description | Example |
|-------|------|----------|-------------|---------|
| `GrLivArea` | integer | ✅ | Above-ground living area in sq ft | `1800` |
| `BedroomAbvGr` | integer | ✅ | Number of bedrooms above ground | `3` |
| `FullBath` | integer | ✅ | Number of full bathrooms | `2` |
| `TotalBsmtSF` | integer | ✅ | Total basement area in sq ft | `900` |
| `YearBuilt` | integer | ✅ | Year the house was originally built | `2001` |
| `GarageCars` | integer | ✅ | Garage capacity (number of cars) | `2` |

**Request — curl**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "GrLivArea": 1800,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "TotalBsmtSF": 900,
    "YearBuilt": 2001,
    "GarageCars": 2
  }'
```

**Request — Python (requests)**
```python
import requests

url = "http://localhost:8000/predict"

payload = {
    "GrLivArea":    1800,
    "BedroomAbvGr": 3,
    "FullBath":     2,
    "TotalBsmtSF":  900,
    "YearBuilt":    2001,
    "GarageCars":   2
}

response = requests.post(url, json=payload)
data = response.json()

print(f"Predicted Price : ${data['predicted_price']:,.0f}")
print(f"Low  Estimate   : ${data['predicted_price_low']:,.0f}")
print(f"High Estimate   : ${data['predicted_price_high']:,.0f}")
```

**Request — JavaScript (fetch)**
```javascript
const response = await fetch("http://localhost:8000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    GrLivArea:    1800,
    BedroomAbvGr: 3,
    FullBath:     2,
    TotalBsmtSF:  900,
    YearBuilt:    2001,
    GarageCars:   2
  })
});

const data = await response.json();
console.log(`Predicted Price: $${data.predicted_price.toLocaleString()}`);
```

**Response**
```json
{
  "predicted_price": 198450.75,
  "predicted_price_low": 178605.68,
  "predicted_price_high": 218295.83,
  "currency": "USD",
  "confidence_interval": "±10%",
  "inputs": {
    "GrLivArea": 1800,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "TotalBsmtSF": 900,
    "YearBuilt": 2001,
    "GarageCars": 2
  }
}
```

**Response Fields**

| Field | Type | Description |
|-------|------|-------------|
| `predicted_price` | float | Point estimate of sale price in USD |
| `predicted_price_low` | float | Lower bound (−10% confidence band) |
| `predicted_price_high` | float | Upper bound (+10% confidence band) |
| `currency` | string | Always `"USD"` |
| `confidence_interval` | string | Always `"±10%"` |
| `inputs` | object | Echo of the input features sent |

**Error Responses**

| Status | Reason |
|--------|--------|
| `422 Unprocessable Entity` | Invalid or missing field in request body |
| `503 Service Unavailable` | Model not loaded (call `GET /model/retrain`) |

---

### `GET /model/metrics`

Returns the trained model's performance metrics evaluated on the held-out test set.

**Request**
```bash
curl http://localhost:8000/model/metrics
```

**Response**
```json
{
  "r2": 0.7934,
  "rmse": 37842.15,
  "mae": 26105.60,
  "training_samples": 1168,
  "test_samples": 292,
  "coefficients": {
    "GrLivArea":    0.182341,
    "BedroomAbvGr": -0.019204,
    "FullBath":     0.003812,
    "TotalBsmtSF":  0.063118,
    "YearBuilt":    0.118044,
    "GarageCars":   0.091265
  },
  "intercept": 11.932811
}
```

**Metrics Explained**

| Metric | Value | What it means |
|--------|-------|---------------|
| `r2` | 0.79 | The model explains 79% of the variance in house prices |
| `rmse` | ~$37K | Average prediction error (in dollars) |
| `mae` | ~$26K | Median prediction error (less sensitive to outliers) |
| `coefficients` | — | Weight of each feature (log-scale; higher = stronger effect) |

---

### `GET /model/retrain`

Retrains the model from scratch using `train.csv`. Returns the updated metrics.

**Request**
```bash
curl http://localhost:8000/model/retrain
```

**Response**
```json
{
  "message": "✅ Model retrained successfully.",
  "metrics": {
    "r2": 0.7934,
    "rmse": 37842.15,
    "mae": 26105.60,
    "training_samples": 1168,
    "test_samples": 292
  }
}
```

---

## 💻 Run Locally

### Prerequisites
- Python 3.9+
- Git

### Clone & Install

```bash
git clone https://github.com/Abhisheknath25/PRODIGY_ML_01.git
cd PRODIGY_ML_01
pip install -r requirements.txt
```

### Run the Streamlit Web App

```bash
streamlit run app.py
```

Open: **http://localhost:8501**

### Run the FastAPI REST API

```bash
python api.py
```

Open: **http://localhost:8000/docs** (Swagger UI)

---

## 📁 Project Structure

```
PRODIGY_ML_01/
│
├── app.py               # Streamlit web app (interactive UI)
├── api.py               # FastAPI REST API (HTTP endpoints)
├── model.py             # Shared ML logic (training, prediction)
├── train.csv            # Ames Housing Dataset (1,460 houses)
├── requirements.txt     # Python dependencies
│
├── .streamlit/
│   └── config.toml      # Custom dark theme for Streamlit
│
└── ML_Task_01.py        # Original script (legacy)
```

---

## 🤖 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression |
| Features | 6 |
| Target transformation | `log1p(SalePrice)` |
| Preprocessing | `StandardScaler` |
| Train/Test Split | 80% / 20% |
| R² Score | ~0.79 |
| RMSE | ~$37,000 |
| MAE | ~$26,000 |

---

## 📊 Dataset

- **Name:** Ames Housing Dataset
- **Source:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Samples:** 1,460 residential homes
- **Target:** `SalePrice` — sale price in USD

---

## 👤 Author

**Abhisheknath25** | Prodigy InfoTech ML Internship — Task 1

---

<div align="center">

⭐ **Star this repo if you found it helpful!** ⭐

**Live App → [https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

</div>
