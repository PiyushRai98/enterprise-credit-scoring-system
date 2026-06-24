"""
Model Evaluation module for Credit Risk Scoring Platform.
Generates comprehensive evaluation metrics, plots, and comparison reports.
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Any, Optional
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR, METRICS_DIR, REPORTS_DIR
from src.utils import get_logger, timer, save_metrics

logger = get_logger(__name__)

# Set plot style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def compute_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true, y_pred_proba)),
        "threshold": threshold,
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["true_negatives"] = int(cm[0, 0])
    metrics["false_positives"] = int(cm[0, 1])
    metrics["false_negatives"] = int(cm[1, 0])
    metrics["true_positives"] = int(cm[1, 1])
    
    return metrics


@timer
def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_plots: bool = True,
) -> Dict[str, float]:
    """
    Full evaluation of a single model with metrics and plots.
    
    Args:
        model_name: Name for labeling
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_plots: Whether to save plots to disk
        
    Returns:
        Dictionary of metrics
    """
    metrics = compute_metrics(y_true, y_pred_proba)
    
    # Save metrics
    save_metrics(metrics, METRICS_DIR / f"{model_name}_metrics.json")
    
    if save_plots:
        plot_roc_curve(y_true, y_pred_proba, model_name)
        plot_precision_recall_curve(y_true, y_pred_proba, model_name)
        plot_confusion_matrix(y_true, y_pred_proba, model_name)
    
    logger.info(f"\n{model_name} Evaluation:")
    logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC: {metrics['pr_auc']:.4f}")
    logger.info(f"  F1: {metrics['f1_score']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    
    return metrics


@timer
def evaluate_all_models(
    results: Dict[str, Dict],
    y_true: np.ndarray,
) -> pd.DataFrame:
    """
    Evaluate all trained models and create comparison table.
    
    Args:
        results: Cross-validation results from train_all_models
        y_true: True target values
        
    Returns:
        Comparison DataFrame
    """
    all_metrics = []
    
    for model_name, result in results.items():
        metrics = evaluate_model(
            model_name,
            y_true,
            result["oof_predictions"],
        )
        metrics["model"] = model_name
        metrics["cv_mean_auc"] = result["mean_score"]
        metrics["cv_std_auc"] = result["std_score"]
        metrics["training_duration"] = result.get("training_duration", 0)
        all_metrics.append(metrics)
    
    comparison = pd.DataFrame(all_metrics)
    comparison = comparison.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    
    # Save comparison
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    
    # Create comparison plot
    plot_model_comparison(comparison)
    
    logger.info(f"\nModel Comparison:\n{comparison[['model', 'roc_auc', 'pr_auc', 'f1_score', 'precision', 'recall']].to_string()}")
    
    return comparison


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve - {model_name}", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    if save_path is None:
        save_path = FIGURES_DIR / f"roc_curve_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2, label=f"{model_name} (PR-AUC = {pr_auc:.4f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve - {model_name}", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    if save_path is None:
        save_path = FIGURES_DIR / f"pr_curve_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
    save_path: Optional[Path] = None,
) -> None:
    """Plot and save confusion matrix."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Repaid", "Default"],
        yticklabels=["Repaid", "Default"],
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14)
    
    if save_path is None:
        save_path = FIGURES_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame, save_path: Optional[Path] = None) -> None:
    """Plot model comparison bar chart."""
    metrics_to_plot = ["roc_auc", "pr_auc", "f1_score", "precision", "recall"]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(comparison))
    width = 0.15
    
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i * width, comparison[metric], width, label=metric.upper())
    
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison", fontsize=14)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(comparison["model"], rotation=30, ha="right")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")
    
    if save_path is None:
        save_path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str,
    top_n: int = 30,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Plot and return feature importance.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        model_name: Model name for labeling
        top_n: Number of top features to display
        save_path: Optional custom save path
        
    Returns:
        DataFrame of feature importances
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        logger.warning(f"Model {model_name} does not have feature importances")
        return pd.DataFrame()
    
    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    
    # Plot top N
    fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.3)))
    top_features = fi_df.head(top_n)
    ax.barh(range(len(top_features)), top_features["importance"], align="center")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features["feature"])
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Feature Importance - {model_name} (Top {top_n})", fontsize=14)
    ax.invert_yaxis()
    
    if save_path is None:
        save_path = FIGURES_DIR / f"feature_importance_{model_name}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    # Save to CSV
    fi_df.to_csv(METRICS_DIR / f"feature_importance_{model_name}.csv", index=False)
    
    return fi_df
