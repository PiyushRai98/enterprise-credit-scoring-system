"""
Model Training module for Credit Risk Scoring Platform.
Implements training for multiple models with cross-validation,
hyperparameter tuning via Optuna, and class imbalance handling.
"""

import numpy as np
import pandas as pd
import time
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import optuna

from src.config import (
    RANDOM_STATE, N_FOLDS, MODELS_DIR, OPTUNA_N_TRIALS,
    EARLY_STOPPING_ROUNDS, MODEL_NAMES, IMBALANCE_STRATEGIES,
)
from src.utils import get_logger, timer, save_artifact

logger = get_logger(__name__)

# Suppress Optuna verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_model(model_name: str, params: Optional[Dict] = None) -> Any:
    """
    Get a model instance by name with optional parameters.
    
    Args:
        model_name: Name of the model
        params: Optional hyperparameters
        
    Returns:
        Model instance
    """
    if params is None:
        params = {}
    
    valid_names = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"]
    if model_name not in valid_names:
        raise ValueError(f"Unknown model: {model_name}. Choose from {valid_names}")
    
    if model_name == "logistic_regression":
        return LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            solver="lbfgs",
            **params,
        )
    elif model_name == "random_forest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
    elif model_name == "xgboost":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="auc",
            use_label_encoder=False,
            verbosity=0,
            **params,
        )
    elif model_name == "lightgbm":
        return LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    elif model_name == "catboost":
        return CatBoostClassifier(
            random_state=RANDOM_STATE,
            verbose=0,
            **params,
        )


@timer
def cross_validate_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    params: Optional[Dict] = None,
    n_folds: int = N_FOLDS,
    imbalance_strategy: str = "none",
) -> Dict[str, Any]:
    """
    Perform stratified k-fold cross-validation for a model.
    
    Args:
        model_name: Name of the model
        X: Feature matrix
        y: Target variable
        params: Model hyperparameters
        n_folds: Number of CV folds
        imbalance_strategy: How to handle class imbalance
        
    Returns:
        Dictionary with OOF predictions, fold scores, and mean score
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    oof_predictions = np.zeros(len(X))
    fold_scores = []
    models = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Apply imbalance strategy
        X_train_resampled, y_train_resampled = apply_imbalance_strategy(
            X_train, y_train, imbalance_strategy
        )
        
        # Get model with appropriate params
        model_params = params.copy() if params else {}
        if imbalance_strategy == "class_weight" and model_name != "catboost":
            if model_name in ["logistic_regression", "random_forest"]:
                model_params["class_weight"] = "balanced"
            elif model_name in ["xgboost", "lightgbm"]:
                neg_count = (y_train == 0).sum()
                pos_count = (y_train == 1).sum()
                model_params["scale_pos_weight"] = neg_count / pos_count
        
        model = get_model(model_name, model_params)
        
        # Fit model
        if model_name in ["xgboost", "lightgbm"]:
            model.fit(
                X_train_resampled, y_train_resampled,
                eval_set=[(X_val, y_val)],
            )
        elif model_name == "catboost":
            model.fit(
                X_train_resampled, y_train_resampled,
                eval_set=(X_val, y_val),
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            )
        else:
            model.fit(X_train_resampled, y_train_resampled)
        
        # Predict probabilities
        y_pred = model.predict_proba(X_val)[:, 1]
        oof_predictions[val_idx] = y_pred
        
        fold_score = roc_auc_score(y_val, y_pred)
        fold_scores.append(fold_score)
        models.append(model)
        
        logger.info(f"  Fold {fold + 1}/{n_folds} - ROC-AUC: {fold_score:.4f}")
    
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    logger.info(f"  Mean ROC-AUC: {mean_score:.4f} (+/- {std_score:.4f})")
    
    return {
        "model_name": model_name,
        "oof_predictions": oof_predictions,
        "fold_scores": fold_scores,
        "mean_score": mean_score,
        "std_score": std_score,
        "models": models,
        "params": params,
        "imbalance_strategy": imbalance_strategy,
    }


def apply_imbalance_strategy(
    X: pd.DataFrame,
    y: pd.Series,
    strategy: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply class imbalance handling strategy.
    
    Args:
        X: Features
        y: Target
        strategy: One of 'none', 'class_weight', 'smote'
        
    Returns:
        Resampled X and y
    """
    if strategy == "smote":
        smote = SMOTE(random_state=RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)
    
    # For 'none' and 'class_weight', return as-is
    # (class_weight is handled in model params)
    return X, y


@timer
def train_all_models(
    X: pd.DataFrame,
    y: pd.Series,
    model_names: Optional[List[str]] = None,
    imbalance_strategy: str = "class_weight",
) -> Dict[str, Dict]:
    """
    Train all specified models with cross-validation.
    
    Args:
        X: Feature matrix
        y: Target variable
        model_names: List of model names to train
        imbalance_strategy: Imbalance handling strategy
        
    Returns:
        Dictionary of results for each model
    """
    if model_names is None:
        model_names = MODEL_NAMES
    
    results = {}
    
    for name in model_names:
        logger.info(f"\nTraining {name}...")
        start_time = time.time()
        
        result = cross_validate_model(
            model_name=name,
            X=X,
            y=y,
            imbalance_strategy=imbalance_strategy,
        )
        
        result["training_duration"] = time.time() - start_time
        results[name] = result
    
    return results


@timer
def compare_imbalance_strategies(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str = "lightgbm",
) -> pd.DataFrame:
    """
    Compare different class imbalance strategies.
    
    Returns:
        DataFrame with strategy comparison results
    """
    results = []
    
    for strategy in IMBALANCE_STRATEGIES:
        logger.info(f"\nStrategy: {strategy}")
        result = cross_validate_model(
            model_name=model_name,
            X=X,
            y=y,
            imbalance_strategy=strategy,
        )
        results.append({
            "strategy": strategy,
            "mean_roc_auc": result["mean_score"],
            "std_roc_auc": result["std_score"],
        })
    
    comparison = pd.DataFrame(results)
    logger.info(f"\nImbalance Strategy Comparison:\n{comparison}")
    return comparison


# ============================================================
# HYPERPARAMETER TUNING WITH OPTUNA
# ============================================================

def _optuna_objective_rf(trial, X, y):
    """Optuna objective for Random Forest."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "class_weight": "balanced",
    }
    
    result = cross_validate_model("random_forest", X, y, params=params, n_folds=3)
    return result["mean_score"]


def _optuna_objective_xgb(trial, X, y):
    """Optuna objective for XGBoost."""
    neg_count = (y == 0).sum()
    pos_count = (y == 1).sum()
    
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": neg_count / pos_count,
    }
    
    result = cross_validate_model("xgboost", X, y, params=params, n_folds=3)
    return result["mean_score"]


def _optuna_objective_lgbm(trial, X, y):
    """Optuna objective for LightGBM."""
    neg_count = (y == 0).sum()
    pos_count = (y == 1).sum()
    
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "scale_pos_weight": neg_count / pos_count,
    }
    
    result = cross_validate_model("lightgbm", X, y, params=params, n_folds=3)
    return result["mean_score"]


def _optuna_objective_catboost(trial, X, y):
    """Optuna objective for CatBoost."""
    params = {
        "iterations": trial.suggest_int("iterations", 100, 1000),
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        "random_strength": trial.suggest_float("random_strength", 0, 10),
        "auto_class_weights": "Balanced",
    }
    
    result = cross_validate_model("catboost", X, y, params=params, n_folds=3)
    return result["mean_score"]


@timer
def tune_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = OPTUNA_N_TRIALS,
) -> Dict[str, Any]:
    """
    Tune hyperparameters using Optuna.
    
    Args:
        model_name: Model to tune
        X: Features
        y: Target
        n_trials: Number of Optuna trials
        
    Returns:
        Best parameters and score
    """
    objectives = {
        "random_forest": _optuna_objective_rf,
        "xgboost": _optuna_objective_xgb,
        "lightgbm": _optuna_objective_lgbm,
        "catboost": _optuna_objective_catboost,
    }
    
    if model_name not in objectives:
        logger.warning(f"No tuning objective defined for {model_name}")
        return {"best_params": {}, "best_score": 0}
    
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objectives[model_name](trial, X, y),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    
    best_params = study.best_params
    best_score = study.best_value
    
    logger.info(f"Best {model_name} params: {best_params}")
    logger.info(f"Best {model_name} score: {best_score:.4f}")
    
    return {
        "best_params": best_params,
        "best_score": best_score,
        "study": study,
    }


@timer
def train_final_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    params: Optional[Dict] = None,
    save_path: Optional[Path] = None,
) -> Any:
    """
    Train final model on full training data and save.
    
    Args:
        model_name: Model name
        X: Full training features
        y: Full training target
        params: Best hyperparameters
        save_path: Path to save model
        
    Returns:
        Trained model
    """
    model = get_model(model_name, params)
    model.fit(X, y)
    
    if save_path is None:
        save_path = MODELS_DIR / f"best_{model_name}.joblib"
    
    save_artifact(model, save_path, f"final_{model_name}")
    
    return model


def select_best_model(results: Dict[str, Dict]) -> Tuple[str, Dict]:
    """
    Select the best model based on mean ROC-AUC.
    
    Args:
        results: Dictionary of cross-validation results
        
    Returns:
        Tuple of (best_model_name, best_result)
    """
    best_name = max(results, key=lambda x: results[x]["mean_score"])
    best_result = results[best_name]
    
    logger.info(f"\nBest model: {best_name} (ROC-AUC: {best_result['mean_score']:.4f})")
    return best_name, best_result
