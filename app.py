import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from model import load_and_train, predict_price, get_feature_defaults, get_feature_ranges, FEATURES, FEATURE_LABELS

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor | ML App",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
}

/* Hide default header */
header[data-testid="stHeader"] { background: transparent; }

/* Hero section */
.hero {
    background: linear-gradient(135deg, #1a1f35 0%, #0f3460 50%, #533483 100%);
    border-radius: 20px;
    padding: 40px 50px;
    margin-bottom: 30px;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(109,63,200,0.3) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ffffff, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    padding: 0;
    line-height: 1.2;
}
.hero p {
    color: rgba(255,255,255,0.7);
    font-size: 1.1rem;
    margin-top: 12px;
    font-weight: 300;
}

/* Metric cards */
.metric-row {
    display: flex;
    gap: 16px;
    margin-bottom: 28px;
}
.metric-card {
    flex: 1;
    background: linear-gradient(135deg, #1e2433 0%, #252d3d 100%);
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-4px); }
.metric-card .label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #a78bfa;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}
.metric-card .value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #ffffff;
}
.metric-card .sub {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.4);
    margin-top: 4px;
}

/* Prediction card */
.prediction-card {
    background: linear-gradient(135deg, #0f3460 0%, #533483 100%);
    border: 2px solid rgba(167,139,250,0.4);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 20px 60px rgba(83,52,131,0.4);
    margin-bottom: 24px;
}
.prediction-card .label {
    font-size: 0.9rem;
    color: rgba(255,255,255,0.6);
    text-transform: uppercase;
    letter-spacing: 2px;
    font-weight: 600;
    margin-bottom: 12px;
}
.prediction-card .price {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #fb923c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.prediction-card .range {
    font-size: 0.9rem;
    color: rgba(255,255,255,0.5);
    margin-top: 12px;
}

/* Chart containers */
.chart-container {
    background: #1e2433;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 20px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #1a1f35 100%);
    border-right: 1px solid rgba(167,139,250,0.15);
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] label {
    color: rgba(255,255,255,0.85) !important;
    font-weight: 500;
}

/* Tips section */
.tip-card {
    background: linear-gradient(135deg, #1a2744 0%, #1e2433 100%);
    border-left: 3px solid #a78bfa;
    border-radius: 0 12px 12px 0;
    padding: 16px 20px;
    margin-bottom: 12px;
    color: rgba(255,255,255,0.8);
    font-size: 0.9rem;
    line-height: 1.6;
}
.tip-card strong { color: #a78bfa; }

/* Section headers */
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 16px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(167,139,250,0.2);
}
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading model..."):
    model, scaler, stats = load_and_train()

defaults = get_feature_defaults(stats["df"])
ranges = get_feature_ranges(stats["df"])

# ── Sidebar — Inputs ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <div style='font-size: 2.5rem;'>🏠</div>
        <div style='font-size: 1.1rem; font-weight: 700; color: #a78bfa; margin-top: 6px;'>House Features</div>
        <div style='font-size: 0.8rem; color: rgba(255,255,255,0.4); margin-top: 4px;'>Adjust sliders to predict price</div>
    </div>
    <hr style='border-color: rgba(167,139,250,0.15); margin: 16px 0;'/>
    """, unsafe_allow_html=True)

    gr_liv_area = st.slider(
        "🏗️ Living Area (sq ft)",
        min_value=int(ranges["GrLivArea"]["min"]),
        max_value=int(ranges["GrLivArea"]["max"]),
        value=int(defaults["GrLivArea"]),
        step=50,
    )

    total_bsmt_sf = st.slider(
        "🏚️ Basement Area (sq ft)",
        min_value=int(ranges["TotalBsmtSF"]["min"]),
        max_value=int(ranges["TotalBsmtSF"]["max"]),
        value=int(defaults["TotalBsmtSF"]),
        step=50,
    )

    year_built = st.slider(
        "📅 Year Built",
        min_value=int(ranges["YearBuilt"]["min"]),
        max_value=int(ranges["YearBuilt"]["max"]),
        value=int(defaults["YearBuilt"]),
        step=1,
    )

    bedrooms = st.select_slider(
        "🛏️ Bedrooms",
        options=list(range(1, 9)),
        value=int(defaults["BedroomAbvGr"]),
    )

    bathrooms = st.select_slider(
        "🚿 Full Bathrooms",
        options=list(range(1, 5)),
        value=int(defaults["FullBath"]),
    )

    garage_cars = st.select_slider(
        "🚗 Garage Capacity (cars)",
        options=list(range(0, 5)),
        value=int(defaults["GarageCars"]),
    )

    st.markdown("<hr style='border-color: rgba(167,139,250,0.15); margin: 16px 0;'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color: rgba(255,255,255,0.3); text-align:center; padding-bottom:10px;'>
        Model: Linear Regression<br>
        Dataset: Ames Housing (Kaggle)<br>
        Trained on 80% of 1,460 homes
    </div>
    """, unsafe_allow_html=True)

# ── Predict ────────────────────────────────────────────────────────────────────
user_input = {
    "GrLivArea": gr_liv_area,
    "BedroomAbvGr": bedrooms,
    "FullBath": bathrooms,
    "TotalBsmtSF": total_bsmt_sf,
    "YearBuilt": year_built,
    "GarageCars": garage_cars,
}
predicted_price = predict_price(model, scaler, user_input)
low_price = predicted_price * 0.90
high_price = predicted_price * 1.10

# ── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🏠 House Price Predictor</h1>
    <p>Powered by Linear Regression · Ames Housing Dataset · Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)

# ── Layout: Prediction + Metrics ───────────────────────────────────────────────
col_pred, col_metrics = st.columns([1, 1.8], gap="large")

with col_pred:
    st.markdown(f"""
    <div class="prediction-card">
        <div class="label">✨ Estimated Sale Price</div>
        <div class="price">${predicted_price:,.0f}</div>
        <div class="range">Confidence range: ${low_price:,.0f} – ${high_price:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

    # Input summary
    st.markdown("""<div class='section-title'>📋 Your Inputs</div>""", unsafe_allow_html=True)
    input_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in FEATURES],
        "Value": [
            f"{gr_liv_area:,} sq ft",
            f"{bedrooms} beds",
            f"{bathrooms} baths",
            f"{total_bsmt_sf:,} sq ft",
            str(year_built),
            f"{garage_cars} car(s)",
        ]
    })
    st.dataframe(
        input_df,
        hide_index=True,
        width="stretch",
    )

with col_metrics:
    st.markdown("""<div class='section-title'>📊 Model Performance</div>""", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">R² Score</div>
            <div class="value">{stats['r2']:.3f}</div>
            <div class="sub">Variance explained</div>
        </div>
        <div class="metric-card">
            <div class="label">RMSE</div>
            <div class="value">${stats['rmse']/1000:.1f}K</div>
            <div class="sub">Root mean sq error</div>
        </div>
        <div class="metric-card">
            <div class="label">MAE</div>
            <div class="value">${stats['mae']/1000:.1f}K</div>
            <div class="sub">Mean abs error</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature importance chart
    fi = stats["feature_importance"]
    colors = ["#f472b6" if c > 0 else "#6366f1" for c in fi["Coefficient"]]
    fig_fi = go.Figure(go.Bar(
        x=fi["Coefficient"],
        y=fi["Feature"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{c:.3f}" for c in fi["Coefficient"]],
        textposition="outside",
        textfont=dict(color="rgba(255,255,255,0.7)", size=11),
    ))
    fig_fi.update_layout(
        title=dict(text="Feature Importance (Coefficients)", font=dict(color="#a78bfa", size=14)),
        xaxis=dict(showgrid=False, zeroline=True, zerolinecolor="rgba(255,255,255,0.1)",
                   tickfont=dict(color="rgba(255,255,255,0.5)")),
        yaxis=dict(showgrid=False, tickfont=dict(color="rgba(255,255,255,0.8)", size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=60, t=40, b=10),
        height=280,
    )
    st.plotly_chart(fig_fi, width="stretch")

# ── Charts Row ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""<div class='section-title'>📈 Model Analysis Charts</div>""", unsafe_allow_html=True)

chart_col1, chart_col2 = st.columns(2, gap="large")

with chart_col1:
    # Actual vs Predicted scatter
    sample_idx = np.random.choice(len(stats["y_test"]), size=min(300, len(stats["y_test"])), replace=False)
    y_actual_sample = stats["y_test"][sample_idx]
    y_pred_sample = stats["y_pred"][sample_idx]

    fig_avp = go.Figure()
    fig_avp.add_trace(go.Scatter(
        x=y_actual_sample / 1000,
        y=y_pred_sample / 1000,
        mode="markers",
        marker=dict(
            color=y_pred_sample / 1000,
            colorscale="Plasma",
            size=6,
            opacity=0.75,
            showscale=False,
        ),
        name="Predictions",
    ))
    # Perfect prediction line
    min_val = min(y_actual_sample.min(), y_pred_sample.min()) / 1000
    max_val = max(y_actual_sample.max(), y_pred_sample.max()) / 1000
    fig_avp.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        line=dict(color="#a78bfa", dash="dash", width=2),
        name="Perfect Prediction",
    ))
    fig_avp.update_layout(
        title=dict(text="Actual vs Predicted Prices ($K)", font=dict(color="#a78bfa", size=14)),
        xaxis=dict(title="Actual Price ($K)", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="rgba(255,255,255,0.5)")),
        yaxis=dict(title="Predicted Price ($K)", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="rgba(255,255,255,0.5)")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30,36,51,0.6)",
        legend=dict(font=dict(color="rgba(255,255,255,0.6)"), bgcolor="rgba(0,0,0,0)"),
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_avp, width="stretch")

with chart_col2:
    # Residuals distribution
    residuals_k = stats["residuals"] / 1000
    fig_res = go.Figure()
    fig_res.add_trace(go.Histogram(
        x=residuals_k,
        nbinsx=40,
        marker=dict(
            color="rgba(167,139,250,0.7)",
            line=dict(color="rgba(167,139,250,1)", width=1)
        ),
        name="Residuals",
    ))
    fig_res.add_vline(x=0, line=dict(color="#f472b6", width=2, dash="dash"))
    fig_res.update_layout(
        title=dict(text="Residuals Distribution ($K)", font=dict(color="#a78bfa", size=14)),
        xaxis=dict(title="Residual ($K)", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="rgba(255,255,255,0.5)")),
        yaxis=dict(title="Count", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="rgba(255,255,255,0.5)")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30,36,51,0.6)",
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
    )
    st.plotly_chart(fig_res, width="stretch")

# ── Tips Section ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""<div class='section-title'>💡 Price Insights & Tips</div>""", unsafe_allow_html=True)

tips_col1, tips_col2 = st.columns(2, gap="large")

with tips_col1:
    st.markdown("""
    <div class="tip-card">
        <strong>🏗️ Living Area is the #1 driver</strong><br>
        Each additional 100 sq ft of above-ground living area adds approximately $10,000–$15,000 to the sale price on average.
    </div>
    <div class="tip-card">
        <strong>📅 Newer homes command a premium</strong><br>
        A home built in 2000 vs 1970 can be worth 15–25% more, even with the same square footage.
    </div>
    """, unsafe_allow_html=True)

with tips_col2:
    st.markdown("""
    <div class="tip-card">
        <strong>🚗 Garage adds value beyond parking</strong><br>
        A 2-car garage vs no garage typically adds $15,000–$25,000 to a home's value in the Ames market.
    </div>
    <div class="tip-card">
        <strong>📊 Model Caveat</strong><br>
        This Linear Regression model explains ~{r2:.0%} of price variance. Advanced models (XGBoost, Random Forest) can push this to 90%+.
    </div>
    """.format(r2=stats["r2"]), unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border-color: rgba(255,255,255,0.08); margin: 30px 0 20px 0;'/>
<div style='text-align:center; color: rgba(255,255,255,0.3); font-size:0.8rem; padding-bottom: 20px;'>
    Built with ❤️ using Streamlit &nbsp;·&nbsp; 
    Data: Ames Housing Dataset (Kaggle) &nbsp;·&nbsp;
    Model: Scikit-learn Linear Regression &nbsp;·&nbsp;
    PRODIGY_ML_01 — Internship Task 1
</div>
""", unsafe_allow_html=True)
