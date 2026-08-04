from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from typing import Optional
import uvicorn

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="House Price Prediction API",
    description="""
## 🏠 House Price Prediction REST API

Predict residential house sale prices using a **Linear Regression** model  
trained on the Ames Housing Dataset (1,460 homes).

### Quick Start
Send a **POST /predict** request with house features and get back a predicted price instantly.

### Live Streamlit App
[https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/](https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/)
    """,
    version="1.0.0",
    contact={
        "name": "Abhisheknath25",
        "url": "https://github.com/Abhisheknath25/PRODIGY_ML_01",
    },
    license_info={"name": "MIT"},
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global model state ─────────────────────────────────────────────────────────
MODEL = None
SCALER = None
STATS = None

FEATURES = ["GrLivArea", "BedroomAbvGr", "FullBath", "TotalBsmtSF", "YearBuilt", "GarageCars"]

FEATURE_INFO = {
    "GrLivArea":    {"label": "Above Ground Living Area",  "unit": "sq ft", "min": 438,  "max": 3228, "median": 1464},
    "BedroomAbvGr": {"label": "Bedrooms Above Ground",     "unit": "count", "min": 1,    "max": 6,    "median": 3},
    "FullBath":     {"label": "Full Bathrooms",            "unit": "count", "min": 1,    "max": 3,    "median": 2},
    "TotalBsmtSF":  {"label": "Total Basement Area",       "unit": "sq ft", "min": 0,    "max": 2153, "median": 991},
    "YearBuilt":    {"label": "Year Built",                "unit": "year",  "min": 1900, "max": 2010, "median": 1973},
    "GarageCars":   {"label": "Garage Capacity",           "unit": "cars",  "min": 0,    "max": 4,    "median": 2},
}


def train_model():
    """Load data and train model on startup."""
    global MODEL, SCALER, STATS

    df = pd.read_csv("train.csv")
    for col in FEATURES:
        df[col] = df[col].fillna(df[col].median())
    df["SalePrice"] = df["SalePrice"].fillna(df["SalePrice"].median())

    X = df[FEATURES]
    y = np.log1p(df["SalePrice"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)

    y_pred     = model.predict(X_test_s)
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)

    MODEL  = model
    SCALER = scaler
    STATS  = {
        "r2":   round(r2_score(y_test, y_pred), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))), 2),
        "mae":  round(float(mean_absolute_error(y_test_orig, y_pred_orig)), 2),
        "training_samples": int(len(X_train)),
        "test_samples":     int(len(X_test)),
        "coefficients": {
            feat: round(float(coef), 6)
            for feat, coef in zip(FEATURES, model.coef_)
        },
        "intercept": round(float(model.intercept_), 6),
    }
    print("✅ Model trained successfully.")


# Train on startup
@app.on_event("startup")
def startup_event():
    train_model()


# ── Schemas ────────────────────────────────────────────────────────────────────
class HouseFeatures(BaseModel):
    GrLivArea:    int   = Field(1464,  ge=100, le=6000, description="Above-ground living area in square feet", example=1800)
    BedroomAbvGr: int   = Field(3,     ge=0,   le=10,   description="Number of bedrooms above ground",         example=3)
    FullBath:     int   = Field(2,     ge=0,   le=6,    description="Number of full bathrooms",                example=2)
    TotalBsmtSF:  int   = Field(991,   ge=0,   le=6000, description="Total basement area in square feet",      example=900)
    YearBuilt:    int   = Field(1973,  ge=1800, le=2026, description="Year the house was originally built",    example=2001)
    GarageCars:   int   = Field(2,     ge=0,   le=5,    description="Garage capacity in number of cars",       example=2)

    class Config:
        json_schema_extra = {
            "example": {
                "GrLivArea":    1800,
                "BedroomAbvGr": 3,
                "FullBath":     2,
                "TotalBsmtSF":  900,
                "YearBuilt":    2001,
                "GarageCars":   2,
            }
        }


class PredictionResponse(BaseModel):
    predicted_price:     float
    predicted_price_low: float
    predicted_price_high: float
    currency:            str
    confidence_interval: str
    inputs:              dict


class MetricsResponse(BaseModel):
    r2:               float
    rmse:             float
    mae:              float
    training_samples: int
    test_samples:     int
    coefficients:     dict
    intercept:        float


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["General"], summary="API Welcome")
def root():
    """
    Welcome endpoint. Returns basic info about the API.
    """
    return {
        "message":    "🏠 House Price Prediction API",
        "version":    "1.0.0",
        "docs":       "/docs",
        "redoc":      "/redoc",
        "streamlit":  "https://appigyml01-ayga9j3fukya5hk2j4my5t.streamlit.app/",
        "github":     "https://github.com/Abhisheknath25/PRODIGY_ML_01",
        "endpoints": {
            "GET  /health":          "Health check",
            "GET  /features":        "Feature info and valid ranges",
            "POST /predict":         "Predict house price",
            "GET  /model/metrics":   "Model performance metrics",
            "GET  /model/retrain":   "Retrain model on fresh data",
        }
    }


@app.get("/health", tags=["General"], summary="Health Check")
def health():
    """
    Returns the current health status of the API and whether the model is loaded.
    """
    return {
        "status":       "healthy",
        "model_loaded": MODEL is not None,
        "api_version":  "1.0.0",
    }


@app.get("/features", tags=["Model"], summary="Get Feature Info")
def get_features():
    """
    Returns metadata about each input feature:
    - Human-readable label
    - Unit of measurement
    - Recommended min, max, and median values based on the training data
    """
    return {
        "features": FEATURE_INFO,
        "total_features": len(FEATURE_INFO),
        "note": "Use median as a sensible default value for any unknown feature.",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"], summary="Predict House Price")
def predict(house: HouseFeatures):
    """
    **Predict the sale price of a house.**

    Provide the 6 house features and receive:
    - `predicted_price` — point estimate in USD
    - `predicted_price_low` — lower bound of ±10% confidence range
    - `predicted_price_high` — upper bound of ±10% confidence range

    ### Feature Guide
    | Field | Description | Typical Range |
    |-------|-------------|---------------|
    | GrLivArea | Above-ground living area (sq ft) | 438 – 3,228 |
    | BedroomAbvGr | Bedrooms above ground | 1 – 6 |
    | FullBath | Full bathrooms | 1 – 3 |
    | TotalBsmtSF | Basement area (sq ft) | 0 – 2,153 |
    | YearBuilt | Year house was built | 1900 – 2010 |
    | GarageCars | Garage capacity (cars) | 0 – 4 |
    """
    if MODEL is None or SCALER is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Try GET /model/retrain.")

    input_data = pd.DataFrame([house.dict()])[FEATURES]
    input_scaled = SCALER.transform(input_data)
    log_price = MODEL.predict(input_scaled)[0]
    price = float(np.expm1(log_price))

    return PredictionResponse(
        predicted_price=round(price, 2),
        predicted_price_low=round(price * 0.90, 2),
        predicted_price_high=round(price * 1.10, 2),
        currency="USD",
        confidence_interval="±10%",
        inputs=house.dict(),
    )


@app.get("/model/metrics", response_model=MetricsResponse, tags=["Model"], summary="Model Performance Metrics")
def model_metrics():
    """
    Returns the trained model's performance metrics evaluated on the held-out test set (20% of data):

    - **r2** — R² score (proportion of variance explained; closer to 1.0 is better)
    - **rmse** — Root Mean Squared Error in USD (lower is better)
    - **mae** — Mean Absolute Error in USD (lower is better)
    - **coefficients** — Weight of each feature in the linear model
    - **intercept** — Model intercept term
    """
    if STATS is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return MetricsResponse(**STATS)


@app.get("/model/retrain", tags=["Model"], summary="Retrain the Model")
def retrain():
    """
    Retrains the Linear Regression model from scratch on `train.csv`.
    Useful if the data has been updated. Returns updated metrics.
    """
    try:
        train_model()
        return {
            "message": "✅ Model retrained successfully.",
            "metrics": STATS,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
