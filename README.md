<div align="center">

# 🏠 House Price Predictor

### PRODIGY\_ML\_01 — Internship Task 1

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

**A Linear Regression model that predicts residential house sale prices using the Ames Housing Dataset.**

| 🌐 Live Web App | 📡 Live API | 📖 API Docs |
|:---:|:---:|:---:|
| [Streamlit App](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/) | `https://house-price-api.onrender.com` | `https://house-price-api.onrender.com/docs` |

> **Note:** Replace `house-price-api` in the API URL with your actual Render app name after deployment.  
> See [Deploy the API](#-deploy-the-api-to-render-free) below.

</div>

---

## 📋 Table of Contents

- [Live Links](#-live-links)
- [How to Use the Web App](#-how-to-use-the-web-app)
- [API Endpoints](#-api-endpoints)
- [Deploy the API to Render (Free)](#-deploy-the-api-to-render-free)
- [Run Locally](#-run-locally)
- [Project Structure](#-project-structure)
- [Model Details](#-model-details)

---

## 🔗 Live Links

| Resource | URL |
|----------|-----|
| 🌐 Streamlit Web App | https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/ |
| 📡 REST API Base URL | `https://<your-render-app-name>.onrender.com` |
| 📖 Swagger UI (API Docs) | `https://<your-render-app-name>.onrender.com/docs` |
| 📘 ReDoc (API Docs) | `https://<your-render-app-name>.onrender.com/redoc` |
| 💻 GitHub Repo | https://github.com/Abhisheknath25/PRODIGY_ML_01 |

---

## 🖥️ How to Use the Web App

Visit: **[https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)**

1. Use the **sidebar sliders** to set house features (living area, bedrooms, bathrooms, year built, etc.)
2. The **Estimated Sale Price** updates instantly in the center card
3. Scroll down to explore 3 **interactive charts** — feature importance, actual vs predicted, and residuals

---

## 📡 API Endpoints

The REST API is built with **FastAPI**. Once deployed on Render, replace `localhost:8000` with your live Render URL in all examples below.

```
Base URL (local):   http://localhost:8000
Base URL (deployed): https://<your-app-name>.onrender.com
```

> 💡 **Interactive Docs:** After deploying, open `https://<your-app-name>.onrender.com/docs`  
> to test all endpoints directly in your browser — no code needed!

---

### `GET /` — Welcome

Returns a list of all available endpoints.

```bash
# Local
curl https://house-price-api.onrender.com/

# Deployed
curl https://<your-app-name>.onrender.com/
```

**Response:**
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

### `GET /health` — Health Check

Check if the API is live and the model is loaded.

```bash
curl https://<your-app-name>.onrender.com/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "api_version": "1.0.0"
}
```

---

### `GET /features` — Feature Metadata

Returns valid input ranges for each house feature. Use this to validate inputs before calling `/predict`.

```bash
curl https://<your-app-name>.onrender.com/features
```

**Response:**
```json
{
  "features": {
    "GrLivArea":    { "label": "Above Ground Living Area", "unit": "sq ft", "min": 438,  "max": 3228, "median": 1464 },
    "BedroomAbvGr": { "label": "Bedrooms Above Ground",    "unit": "count", "min": 1,    "max": 6,    "median": 3    },
    "FullBath":     { "label": "Full Bathrooms",           "unit": "count", "min": 1,    "max": 3,    "median": 2    },
    "TotalBsmtSF":  { "label": "Total Basement Area",      "unit": "sq ft", "min": 0,    "max": 2153, "median": 991  },
    "YearBuilt":    { "label": "Year Built",               "unit": "year",  "min": 1900, "max": 2010, "median": 1973 },
    "GarageCars":   { "label": "Garage Capacity",          "unit": "cars",  "min": 0,    "max": 4,    "median": 2    }
  },
  "total_features": 6
}
```

---

### `POST /predict` ⭐ — Predict House Price

**The main endpoint.** Send 6 house features as JSON, get back the predicted sale price.

#### Request Body

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `GrLivArea` | integer | Above-ground living area (sq ft) | `1800` |
| `BedroomAbvGr` | integer | Number of bedrooms above ground | `3` |
| `FullBath` | integer | Number of full bathrooms | `2` |
| `TotalBsmtSF` | integer | Total basement area (sq ft) | `900` |
| `YearBuilt` | integer | Year the house was built | `2001` |
| `GarageCars` | integer | Garage capacity (number of cars) | `2` |

#### Using curl

```bash
curl -X POST https://<your-app-name>.onrender.com/predict \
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

#### Using Python

```python
import requests

API_URL = "https://<your-app-name>.onrender.com"   # 👈 replace with your Render URL

payload = {
    "GrLivArea":    1800,
    "BedroomAbvGr": 3,
    "FullBath":     2,
    "TotalBsmtSF":  900,
    "YearBuilt":    2001,
    "GarageCars":   2
}

response = requests.post(f"{API_URL}/predict", json=payload)
data = response.json()

print(f"Predicted Price : ${data['predicted_price']:,.0f}")
print(f"Low  Estimate   : ${data['predicted_price_low']:,.0f}")
print(f"High Estimate   : ${data['predicted_price_high']:,.0f}")
```

#### Using JavaScript (fetch)

```javascript
const API_URL = "https://<your-app-name>.onrender.com";  // 👈 replace with your Render URL

const response = await fetch(`${API_URL}/predict`, {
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
console.log(`Range: $${data.predicted_price_low.toLocaleString()} – $${data.predicted_price_high.toLocaleString()}`);
```

#### Response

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

#### Error Responses

| HTTP Status | Meaning |
|-------------|---------|
| `200 OK` | Prediction successful |
| `422 Unprocessable Entity` | Missing or invalid field in request body |
| `503 Service Unavailable` | Model not loaded — call `GET /model/retrain` |

---

### `GET /model/metrics` — Model Performance

Returns the model's evaluation metrics on the held-out test set.

```bash
curl https://<your-app-name>.onrender.com/model/metrics
```

**Response:**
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

| Metric | Meaning |
|--------|---------|
| `r2` | 79% of price variance is explained by the model |
| `rmse` | Average prediction error in dollars |
| `mae` | Median prediction error (less affected by outliers) |
| `coefficients` | Feature weights — higher = stronger price influence |

---

### `GET /model/retrain` — Retrain

Retrains the model fresh from `train.csv`. Useful after updating data.

```bash
curl https://<your-app-name>.onrender.com/model/retrain
```

**Response:**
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

## 🚀 Deploy the API to Render (Free)

Deploy the FastAPI backend so anyone can call the endpoints via a public URL.

### Step 1 — Sign Up / Log In
Go to **[https://render.com](https://render.com)** and sign in with your **GitHub** account.

### Step 2 — Create a New Web Service
- Click **"New +"** → **"Web Service"**
- Connect your GitHub repo: **`Abhisheknath25/PRODIGY_ML_01`**

### Step 3 — Configure the Service

| Setting | Value |
|---------|-------|
| **Name** | `house-price-api` (or any name you choose) |
| **Runtime** | `Python 3` |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `uvicorn api:app --host 0.0.0.0 --port $PORT` |
| **Instance Type** | `Free` |

### Step 4 — Deploy!
Click **"Create Web Service"**. Render will:
1. Clone your GitHub repo
2. Run `pip install -r requirements.txt`
3. Start the FastAPI server

After ~3 minutes you'll get a live URL like:
```
https://house-price-api.onrender.com
```

### Step 5 — Update the README
Replace `<your-app-name>` everywhere in this README with your actual Render app name.

> ⚠️ **Free tier note:** The free Render service sleeps after 15 minutes of inactivity.  
> The first request after sleep takes ~30 seconds to wake up. Subsequent requests are instant.

---

## 💻 Run Locally

```bash
# Clone the repo
git clone https://github.com/Abhisheknath25/PRODIGY_ML_01.git
cd PRODIGY_ML_01

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit web app
streamlit run app.py
# → Open http://localhost:8501

# Run the FastAPI REST API (in a separate terminal)
python api.py
# → Open http://localhost:8000/docs
```

---

## 📁 Project Structure

```
PRODIGY_ML_01/
│
├── app.py              # Streamlit web app (interactive UI + charts)
├── api.py              # FastAPI REST API (HTTP endpoints)
├── model.py            # Shared ML logic (train, predict, utilities)
├── train.csv           # Ames Housing Dataset (1,460 houses)
├── requirements.txt    # Python dependencies
├── render.yaml         # Render.com deployment config
│
├── .streamlit/
│   └── config.toml     # Custom dark theme for Streamlit
│
└── ML_Task_01.py       # Original script (legacy)
```

---

## 🤖 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression |
| Features used | 6 |
| Target | `log1p(SalePrice)` → converted back to USD |
| Preprocessing | StandardScaler |
| Train / Test split | 80% / 20% |
| R² Score | ~0.79 |
| RMSE | ~$37,000 |
| MAE | ~$26,000 |

### Features

| Feature | Description |
|---------|-------------|
| `GrLivArea` | Above-ground living area (sq ft) |
| `BedroomAbvGr` | Bedrooms above ground |
| `FullBath` | Full bathrooms |
| `TotalBsmtSF` | Total basement area (sq ft) |
| `YearBuilt` | Original construction year |
| `GarageCars` | Garage capacity (cars) |

---

## 📊 Dataset

- **Source:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Samples:** 1,460 residential homes in Ames, Iowa
- **Target:** `SalePrice` in USD

---

## 👤 Author

**Abhisheknath25** | Prodigy InfoTech ML Internship — Task 1

---

<div align="center">

⭐ **Star this repo if you found it useful!** ⭐

🌐 [Streamlit App](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/) &nbsp;·&nbsp;
📡 [API Docs](https://house-price-api.onrender.com/docs) &nbsp;·&nbsp;
💻 [GitHub](https://github.com/Abhisheknath25/PRODIGY_ML_01)

</div>
