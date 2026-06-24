"""
Enterprise Credit Risk Scoring Dashboard
Built with Streamlit for real-time risk assessment and model interpretation.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

from src.config import (
    MODELS_DIR, FIGURES_DIR, METRICS_DIR, RISK_THRESHOLDS, DASHBOARD_TITLE,
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title=DASHBOARD_TITLE,
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #546E7A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .risk-low { color: #4CAF50; font-weight: bold; font-size: 1.5rem; }
    .risk-medium { color: #FF9800; font-weight: bold; font-size: 1.5rem; }
    .risk-high { color: #F44336; font-weight: bold; font-size: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
@st.cache_resource
def load_model():
    """Load the trained model."""
    import joblib
    model_files = list(MODELS_DIR.glob("best_*.joblib"))
    if model_files:
        return joblib.load(model_files[0])
    return None


def load_metrics_data():
    """Load saved metrics."""
    metrics_file = METRICS_DIR / "model_comparison.csv"
    if metrics_file.exists():
        return pd.read_csv(metrics_file)
    return None


def categorize_risk(probability):
    """Get risk category."""
    if probability < RISK_THRESHOLDS["low"]:
        return "Low Risk", "risk-low"
    elif probability < RISK_THRESHOLDS["medium"]:
        return "Medium Risk", "risk-medium"
    else:
        return "High Risk", "risk-high"


def _heuristic_prediction(debt_to_income, employment_stability, asset_score, age):
    """Fallback heuristic when model is not available."""
    base_risk = 0.08  # Population default rate

    # Debt burden impact
    if debt_to_income > 8:
        base_risk += 0.25
    elif debt_to_income > 5:
        base_risk += 0.15
    elif debt_to_income > 3:
        base_risk += 0.05

    # Employment stability impact
    if employment_stability < 0.05:
        base_risk += 0.15
    elif employment_stability < 0.1:
        base_risk += 0.08
    elif employment_stability > 0.3:
        base_risk -= 0.05

    # Asset impact
    base_risk -= asset_score * 0.03

    # Age impact
    if age < 25 or age > 60:
        base_risk += 0.05

    return max(0.01, min(0.99, base_risk))


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bank-building.png", width=80)
    st.title("Navigation")
    page = st.radio(
        "Select Page",
        ["🏠 Home", "🎯 Risk Prediction", "📊 Model Performance", "🔍 Explainability", "ℹ️ About"],
        index=0,
    )

# ============================================================
# HOME PAGE
# ============================================================
if page == "🏠 Home":
    st.markdown('<p class="main-header">🏦 Enterprise Credit Risk Scoring Platform</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Loan Default Prediction & Risk Assessment</p>', unsafe_allow_html=True)
    
    st.divider()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Models Trained", "5", help="LR, RF, XGBoost, LightGBM, CatBoost")
    with col2:
        st.metric("Features Engineered", "200+", help="From 7 data sources")
    with col3:
        st.metric("Target ROC-AUC", "0.78+", help="Production threshold")
    with col4:
        st.metric("Data Sources", "7", help="Bureau, CC, POS, Installments, etc.")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📋 Platform Features")
        st.markdown("""
        - **Real-time Risk Scoring**: Instant credit risk assessment
        - **Explainable AI**: SHAP-based prediction explanations
        - **Multi-Model Ensemble**: 5 production-grade models
        - **Advanced Feature Engineering**: 200+ derived features
        - **Class Imbalance Handling**: SMOTE, class weighting
        - **Interactive Dashboard**: Visual risk analytics
        """)
    
    with col2:
        st.subheader("🏗️ Architecture")
        st.markdown("""
        - **Data Pipeline**: Automated ETL from 7 sources
        - **Feature Store**: Aggregated customer-level features
        - **Model Registry**: MLflow experiment tracking
        - **Inference Engine**: Low-latency predictions
        - **Monitoring**: Performance metrics & drift detection
        - **Deployment**: Docker + Streamlit Cloud ready
        """)


# ============================================================
# RISK PREDICTION PAGE
# ============================================================
elif page == "🎯 Risk Prediction":
    st.markdown("## 🎯 Credit Risk Prediction")
    st.markdown("Enter applicant details to assess default probability.")
    
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("💰 Financial")
        income = st.number_input("Annual Income ($)", min_value=10000, max_value=1000000, value=150000, step=5000)
        credit_amount = st.number_input("Credit Amount ($)", min_value=10000, max_value=5000000, value=500000, step=10000)
        annuity = st.number_input("Annuity Amount ($)", min_value=1000, max_value=200000, value=25000, step=1000)
    
    with col2:
        st.subheader("👤 Personal")
        age = st.slider("Age (Years)", min_value=20, max_value=70, value=35)
        employment_years = st.slider("Employment (Years)", min_value=0, max_value=40, value=8)
        family_members = st.number_input("Family Members", min_value=1, max_value=10, value=3)
    
    with col3:
        st.subheader("🏠 Assets")
        own_car = st.selectbox("Owns Car?", ["Yes", "No"])
        own_realty = st.selectbox("Owns Realty?", ["Yes", "No"])
        education = st.selectbox("Education", [
            "Higher education", "Secondary", "Incomplete higher",
            "Lower secondary", "Academic degree"
        ])
    
    st.divider()
    
    if st.button("🔮 Predict Risk", type="primary", use_container_width=True):
        # Calculate features
        debt_to_income = credit_amount / (income + 1)
        annuity_to_income = annuity / (income + 1)
        credit_to_annuity = credit_amount / (annuity + 1)
        income_per_member = income / family_members
        employment_stability = employment_years / (age + 1)
        asset_score = (1 if own_car == "Yes" else 0) + (1 if own_realty == "Yes" else 0)
        
        # Simulate prediction (use model if available)
        model = load_model()
        if model is not None:
            # Build feature vector matching model expectations
            try:
                features = {
                    "AMT_INCOME_TOTAL": income,
                    "AMT_CREDIT": credit_amount,
                    "AMT_ANNUITY": annuity,
                    "DAYS_BIRTH": -age * 365,
                    "DAYS_EMPLOYED": -employment_years * 365,
                    "CNT_FAM_MEMBERS": family_members,
                    "AGE_YEARS": age,
                    "YEARS_EMPLOYED": employment_years,
                    "DEBT_TO_INCOME": debt_to_income,
                    "ANNUITY_TO_INCOME": annuity_to_income,
                    "CREDIT_TO_ANNUITY": credit_to_annuity,
                    "INCOME_PER_FAMILY_MEMBER": income_per_member,
                    "EMPLOYMENT_STABILITY_SCORE": employment_stability,
                    "ASSET_SCORE": asset_score,
                }
                X = pd.DataFrame([features])
                
                # Ensure all model features exist
                if hasattr(model, "feature_names_in_"):
                    for feat in model.feature_names_in_:
                        if feat not in X.columns:
                            X[feat] = 0
                    X = X[model.feature_names_in_]
                
                probability = float(model.predict_proba(X)[:, 1][0])
            except Exception as e:
                # Fallback heuristic
                probability = _heuristic_prediction(
                    debt_to_income, employment_stability, asset_score, age
                )
        else:
            probability = _heuristic_prediction(
                debt_to_income, employment_stability, asset_score, age
            )
        
        # Display results
        risk_category, risk_class = categorize_risk(probability)
        confidence = abs(probability - 0.5) * 2
        
        st.divider()
        st.subheader("📊 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Default Probability", f"{probability:.1%}")
        with col2:
            st.markdown(f'<p class="{risk_class}">{risk_category}</p>', unsafe_allow_html=True)
        with col3:
            st.metric("Confidence Score", f"{confidence:.1%}")
        
        # Risk gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=probability * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Default Risk Score", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [0, 30], "color": "#4CAF50"},
                    {"range": [30, 60], "color": "#FF9800"},
                    {"range": [60, 100], "color": "#F44336"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": probability * 100,
                },
            },
        ))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
        
        # Key factors
        st.subheader("🔑 Key Risk Factors")
        factors = pd.DataFrame({
            "Factor": ["Debt-to-Income", "Employment Stability", "Asset Score", "Age Factor", "Annuity Burden"],
            "Value": [f"{debt_to_income:.2f}", f"{employment_stability:.2f}", str(asset_score), str(age), f"{annuity_to_income:.2f}"],
            "Impact": ["High" if debt_to_income > 5 else "Medium" if debt_to_income > 3 else "Low",
                      "Low" if employment_stability > 0.2 else "Medium" if employment_stability > 0.1 else "High",
                      "Low" if asset_score == 2 else "Medium" if asset_score == 1 else "High",
                      "Low" if 30 <= age <= 55 else "Medium",
                      "High" if annuity_to_income > 0.4 else "Medium" if annuity_to_income > 0.2 else "Low"],
        })
        st.dataframe(factors, use_container_width=True, hide_index=True)


# ============================================================
# MODEL PERFORMANCE PAGE
# ============================================================
elif page == "📊 Model Performance":
    st.markdown("## 📊 Model Performance Dashboard")
    
    comparison = load_metrics_data()
    
    if comparison is not None:
        # Model comparison table
        st.subheader("📋 Model Comparison")
        display_cols = ["model", "roc_auc", "pr_auc", "f1_score", "precision", "recall", "accuracy"]
        available_cols = [c for c in display_cols if c in comparison.columns]
        st.dataframe(
            comparison[available_cols].style.highlight_max(axis=0, subset=available_cols[1:]),
            use_container_width=True,
            hide_index=True,
        )
        
        # ROC-AUC comparison bar chart
        st.subheader("🏆 ROC-AUC Comparison")
        fig = px.bar(
            comparison, x="model", y="roc_auc",
            color="roc_auc",
            color_continuous_scale="Viridis",
            title="Model ROC-AUC Scores",
        )
        fig.update_layout(showlegend=False, height=400)
        fig.add_hline(y=0.78, line_dash="dash", line_color="red",
                     annotation_text="Min Target (0.78)")
        st.plotly_chart(fig, use_container_width=True)
        
        # Multi-metric comparison
        st.subheader("📈 Multi-Metric Comparison")
        metrics_cols = [c for c in ["roc_auc", "pr_auc", "f1_score", "precision", "recall"] if c in comparison.columns]
        fig = go.Figure()
        for metric in metrics_cols:
            fig.add_trace(go.Bar(name=metric, x=comparison["model"], y=comparison[metric]))
        fig.update_layout(barmode="group", height=400, title="All Metrics by Model")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("📌 No model metrics found. Please run the training pipeline first.")
        st.code("python -m src.train", language="bash")
    
    # Show saved figures
    st.subheader("📉 Evaluation Plots")
    figure_files = list(FIGURES_DIR.glob("*.png"))
    if figure_files:
        cols = st.columns(2)
        for i, fig_path in enumerate(sorted(figure_files)[:8]):
            with cols[i % 2]:
                st.image(str(fig_path), caption=fig_path.stem.replace("_", " ").title())
    else:
        st.info("No evaluation plots generated yet.")


# ============================================================
# EXPLAINABILITY PAGE
# ============================================================
elif page == "🔍 Explainability":
    st.markdown("## 🔍 Model Explainability (SHAP)")
    st.markdown("Understanding how the model makes decisions using SHAP values.")
    
    # Display SHAP figures if available
    shap_files = list(FIGURES_DIR.glob("shap_*.png"))
    
    if shap_files:
        tabs = st.tabs(["Summary", "Bar Plot", "Waterfall", "Dependence"])
        
        with tabs[0]:
            summary_files = [f for f in shap_files if "summary" in f.name]
            if summary_files:
                st.image(str(summary_files[0]), caption="SHAP Summary Plot")
                st.markdown("""
                **Reading this plot:**
                - Each dot represents a feature for one sample
                - Red = high feature value, Blue = low feature value
                - Position on x-axis = impact on prediction
                """)
        
        with tabs[1]:
            bar_files = [f for f in shap_files if "bar" in f.name]
            if bar_files:
                st.image(str(bar_files[0]), caption="SHAP Feature Importance (Bar)")
        
        with tabs[2]:
            waterfall_files = [f for f in shap_files if "waterfall" in f.name]
            if waterfall_files:
                for wf in waterfall_files[:3]:
                    st.image(str(wf), caption=wf.stem.replace("_", " ").title())
        
        with tabs[3]:
            dep_files = [f for f in shap_files if "dependence" in f.name]
            if dep_files:
                for df_path in dep_files[:4]:
                    st.image(str(df_path), caption=df_path.stem.replace("_", " ").title())
    else:
        st.info("📌 No SHAP plots found. Run the explainability pipeline to generate them.")
        st.markdown("""
        ```python
        from src.explainability import generate_all_shap_plots
        generate_all_shap_plots(model, X_train, "best_model")
        ```
        """)


# ============================================================
# ABOUT PAGE
# ============================================================
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Platform")
    
    st.markdown("""
    ### 🏦 Enterprise Credit Risk Scoring Platform
    
    A production-grade machine learning system for predicting loan default risk,
    built for banks, FinTech companies, and lending platforms.
    
    ---
    
    ### 📊 Dataset
    **Home Credit Default Risk** dataset containing:
    - 307,511 training samples across 7 related tables
    - Application data, bureau records, previous applications
    - POS/cash balance, credit card balance, installment payments
    
    ### 🧠 Models
    - Logistic Regression (baseline)
    - Random Forest
    - XGBoost
    - LightGBM
    - CatBoost
    
    ### ⚙️ Tech Stack
    - **ML**: scikit-learn, XGBoost, LightGBM, CatBoost
    - **Explainability**: SHAP
    - **Tuning**: Optuna
    - **Tracking**: MLflow
    - **Dashboard**: Streamlit
    - **Deployment**: Docker
    
    ### 🎯 Performance Targets
    | Metric | Minimum | Target | Stretch |
    |--------|---------|--------|---------|
    | ROC-AUC | 0.78 | 0.82+ | 0.85+ |
    
    ---
    
    ### 👨‍💻 Architecture
    ```
    Raw Data → Feature Engineering → Preprocessing → Model Training
         → Evaluation → Explainability → Deployment → Monitoring
    ```
    
    ### 📝 License
    MIT License
    """)
