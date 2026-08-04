import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import streamlit as st

FEATURES = ["GrLivArea", "BedroomAbvGr", "FullBath", "TotalBsmtSF", "YearBuilt", "GarageCars"]
FEATURE_LABELS = {
    "GrLivArea": "Above Ground Living Area (sq ft)",
    "BedroomAbvGr": "Bedrooms Above Ground",
    "FullBath": "Full Bathrooms",
    "TotalBsmtSF": "Total Basement Area (sq ft)",
    "YearBuilt": "Year Built",
    "GarageCars": "Garage Capacity (cars)",
}

@st.cache_resource
def load_and_train():
    """Load data, train model, return model + metrics + data."""
    df = pd.read_csv("train.csv")

    # Fill missing values
    for col in FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    df["SalePrice"] = df["SalePrice"].fillna(df["SalePrice"].median())

    X = df[FEATURES]
    y = np.log1p(df["SalePrice"])  # log-transform for better linearity

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    # For charts: actual vs predicted (original scale)
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)
    residuals = y_test_orig - y_pred_orig

    # Metrics on original price scale
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)
    r2 = r2_score(y_test, y_pred)


    feature_importance = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in FEATURES],
        "Coefficient": model.coef_
    }).sort_values("Coefficient", ascending=True)

    stats = {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "y_test": y_test_orig.values,
        "y_pred": y_pred_orig,
        "residuals": residuals.values,
        "feature_importance": feature_importance,
        "df": df,
    }

    return model, scaler, stats


def predict_price(model, scaler, input_dict):
    """Predict house price from a dict of feature values."""
    input_df = pd.DataFrame([input_dict])[FEATURES]
    input_scaled = scaler.transform(input_df)
    log_price = model.predict(input_scaled)[0]
    price = np.expm1(log_price)
    return price


def get_feature_defaults(df):
    """Return median values for each feature as defaults."""
    return {col: float(df[col].median()) for col in FEATURES}


def get_feature_ranges(df):
    """Return (min, max, median) for each feature."""
    ranges = {}
    for col in FEATURES:
        ranges[col] = {
            "min": float(df[col].quantile(0.01)),
            "max": float(df[col].quantile(0.99)),
            "median": float(df[col].median()),
        }
    return ranges
