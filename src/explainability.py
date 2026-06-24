"""
Explainability module for Credit Risk Scoring Platform.
Implements SHAP-based model interpretability.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional
from pathlib import Path

import shap
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, MODELS_DIR
from src.utils import get_logger, timer, save_artifact

logger = get_logger(__name__)


@timer
def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    model_name: str = "model",
    max_samples: int = 1000,
) -> shap.Explanation:
    """
    Compute SHAP values for a model.
    
    Args:
        model: Trained model
        X: Feature matrix
        model_name: Name of the model
        max_samples: Max samples to use for SHAP computation
        
    Returns:
        SHAP Explanation object
    """
    # Sample if dataset is large
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
    else:
        X_sample = X
    
    # Choose appropriate explainer
    if model_name in ["xgboost", "lightgbm", "catboost", "random_forest"]:
        explainer = shap.TreeExplainer(model)
    else:
        # Use KernelExplainer for linear models
        background = shap.sample(X_sample, min(100, len(X_sample)))
        explainer = shap.LinearExplainer(model, background)
    
    shap_values = explainer(X_sample)
    
    logger.info(f"SHAP values computed for {model_name} on {len(X_sample)} samples")
    return shap_values


@timer
def plot_shap_summary(
    shap_values: shap.Explanation,
    model_name: str = "model",
    max_display: int = 20,
    save_path: Optional[Path] = None,
) -> None:
    """Generate SHAP summary plot (beeswarm)."""
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, max_display=max_display, show=False)
    plt.title(f"SHAP Summary Plot - {model_name}", fontsize=14)
    plt.tight_layout()
    
    if save_path is None:
        save_path = FIGURES_DIR / f"shap_summary_{model_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info(f"SHAP summary plot saved to {save_path}")


@timer
def plot_shap_bar(
    shap_values: shap.Explanation,
    model_name: str = "model",
    max_display: int = 20,
    save_path: Optional[Path] = None,
) -> None:
    """Generate SHAP bar plot (mean absolute SHAP values)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title(f"SHAP Feature Importance - {model_name}", fontsize=14)
    plt.tight_layout()
    
    if save_path is None:
        save_path = FIGURES_DIR / f"shap_bar_{model_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info(f"SHAP bar plot saved to {save_path}")


@timer
def plot_shap_dependence(
    shap_values: shap.Explanation,
    feature: str,
    model_name: str = "model",
    save_path: Optional[Path] = None,
) -> None:
    """Generate SHAP dependence plot for a single feature."""
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.dependence_plot(feature, shap_values.values, shap_values.data, show=False)
    plt.title(f"SHAP Dependence - {feature} ({model_name})", fontsize=14)
    plt.tight_layout()
    
    if save_path is None:
        save_path = FIGURES_DIR / f"shap_dependence_{feature}_{model_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


@timer
def plot_shap_waterfall(
    shap_values: shap.Explanation,
    index: int = 0,
    model_name: str = "model",
    save_path: Optional[Path] = None,
) -> None:
    """Generate SHAP waterfall plot for a single prediction."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.waterfall(shap_values[index], max_display=15, show=False)
    plt.title(f"SHAP Waterfall - Sample {index} ({model_name})", fontsize=12)
    plt.tight_layout()
    
    if save_path is None:
        save_path = FIGURES_DIR / f"shap_waterfall_{model_name}_sample{index}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


@timer
def generate_all_shap_plots(
    model: Any,
    X: pd.DataFrame,
    model_name: str = "model",
    top_features: Optional[List[str]] = None,
) -> shap.Explanation:
    """
    Generate all SHAP plots for a model.
    
    Args:
        model: Trained model
        X: Feature matrix
        model_name: Model name
        top_features: Top features for dependence plots
        
    Returns:
        SHAP values
    """
    shap_values = compute_shap_values(model, X, model_name)
    
    # Summary plot
    plot_shap_summary(shap_values, model_name)
    
    # Bar plot
    plot_shap_bar(shap_values, model_name)
    
    # Waterfall for first few samples
    for i in range(min(3, len(shap_values))):
        plot_shap_waterfall(shap_values, index=i, model_name=model_name)
    
    # Dependence plots for top features
    if top_features is None:
        # Get top 5 features by mean |SHAP|
        mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
        feature_names = shap_values.feature_names if hasattr(shap_values, "feature_names") else X.columns.tolist()
        top_idx = np.argsort(mean_abs_shap)[-5:][::-1]
        top_features = [feature_names[i] for i in top_idx]
    
    for feature in top_features:
        try:
            plot_shap_dependence(shap_values, feature, model_name)
        except Exception as e:
            logger.warning(f"Could not create dependence plot for {feature}: {e}")
    
    logger.info(f"All SHAP plots generated for {model_name}")
    return shap_values


def explain_single_prediction(
    model: Any,
    X_instance: pd.DataFrame,
    model_name: str = "model",
) -> Dict:
    """
    Explain a single prediction using SHAP.
    
    Args:
        model: Trained model
        X_instance: Single row DataFrame
        model_name: Model name
        
    Returns:
        Dictionary with prediction explanation
    """
    # Compute SHAP
    if model_name in ["xgboost", "lightgbm", "catboost", "random_forest"]:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_instance)
    
    shap_values = explainer(X_instance)
    
    # Get prediction
    pred_proba = model.predict_proba(X_instance)[0, 1]
    
    # Get top contributing features
    feature_contributions = pd.DataFrame({
        "feature": X_instance.columns,
        "value": X_instance.iloc[0].values,
        "shap_value": shap_values.values[0],
    }).sort_values("shap_value", key=abs, ascending=False)
    
    explanation = {
        "prediction_probability": float(pred_proba),
        "risk_category": _get_risk_category(pred_proba),
        "base_value": float(shap_values.base_values[0]) if hasattr(shap_values, "base_values") else None,
        "top_positive_factors": feature_contributions[feature_contributions["shap_value"] > 0].head(5).to_dict("records"),
        "top_negative_factors": feature_contributions[feature_contributions["shap_value"] < 0].head(5).to_dict("records"),
    }
    
    return explanation


def _get_risk_category(probability: float) -> str:
    """Categorize risk based on default probability."""
    if probability < 0.3:
        return "Low Risk"
    elif probability < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"
