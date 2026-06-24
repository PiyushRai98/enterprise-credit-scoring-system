"""Tests for model training module."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import (
    get_model, cross_validate_model, apply_imbalance_strategy,
    select_best_model,
)


@pytest.fixture
def training_data():
    """Create sample training data."""
    np.random.seed(42)
    n = 500
    n_features = 20
    
    X = pd.DataFrame(
        np.random.randn(n, n_features),
        columns=[f"feature_{i}" for i in range(n_features)],
    )
    # Create some signal
    y = pd.Series((X["feature_0"] + X["feature_1"] + np.random.randn(n) * 0.5 > 0).astype(int))
    
    return X, y


class TestGetModel:
    """Tests for get_model function."""
    
    def test_logistic_regression(self):
        model = get_model("logistic_regression")
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")
    
    def test_random_forest(self):
        model = get_model("random_forest")
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")
    
    def test_xgboost(self):
        model = get_model("xgboost")
        assert hasattr(model, "fit")
    
    def test_lightgbm(self):
        model = get_model("lightgbm")
        assert hasattr(model, "fit")
    
    def test_catboost(self):
        model = get_model("catboost")
        assert hasattr(model, "fit")
    
    def test_invalid_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model("invalid_model")
    
    def test_custom_params(self):
        model = get_model("random_forest", {"n_estimators": 50})
        assert model.n_estimators == 50


class TestCrossValidation:
    """Tests for cross-validation."""
    
    def test_returns_required_keys(self, training_data):
        X, y = training_data
        result = cross_validate_model("logistic_regression", X, y, n_folds=3)
        
        assert "oof_predictions" in result
        assert "fold_scores" in result
        assert "mean_score" in result
        assert "std_score" in result
        assert "models" in result
    
    def test_oof_predictions_shape(self, training_data):
        X, y = training_data
        result = cross_validate_model("logistic_regression", X, y, n_folds=3)
        
        assert len(result["oof_predictions"]) == len(X)
    
    def test_fold_scores_count(self, training_data):
        X, y = training_data
        result = cross_validate_model("logistic_regression", X, y, n_folds=3)
        
        assert len(result["fold_scores"]) == 3
    
    def test_scores_valid_range(self, training_data):
        X, y = training_data
        result = cross_validate_model("logistic_regression", X, y, n_folds=3)
        
        for score in result["fold_scores"]:
            assert 0 <= score <= 1
    
    def test_mean_score_reasonable(self, training_data):
        X, y = training_data
        result = cross_validate_model("logistic_regression", X, y, n_folds=3)
        
        # Should be better than random (0.5) given the signal we put in
        assert result["mean_score"] > 0.5


class TestImbalanceStrategy:
    """Tests for apply_imbalance_strategy."""
    
    def test_none_strategy(self, training_data):
        X, y = training_data
        X_res, y_res = apply_imbalance_strategy(X, y, "none")
        
        assert len(X_res) == len(X)
        assert len(y_res) == len(y)
    
    def test_smote_strategy(self, training_data):
        X, y = training_data
        # Make imbalanced
        mask = (y == 1) | (np.random.rand(len(y)) < 0.3)
        X_imb, y_imb = X[mask], y[mask]
        
        X_res, y_res = apply_imbalance_strategy(X_imb, y_imb, "smote")
        
        # SMOTE should balance classes
        assert abs(y_res.value_counts()[0] - y_res.value_counts()[1]) == 0
    
    def test_class_weight_strategy(self, training_data):
        X, y = training_data
        X_res, y_res = apply_imbalance_strategy(X, y, "class_weight")
        
        # class_weight doesn't change data size
        assert len(X_res) == len(X)


class TestSelectBestModel:
    """Tests for select_best_model."""
    
    def test_selects_highest_score(self):
        results = {
            "model_a": {"mean_score": 0.75},
            "model_b": {"mean_score": 0.82},
            "model_c": {"mean_score": 0.79},
        }
        best_name, best_result = select_best_model(results)
        
        assert best_name == "model_b"
        assert best_result["mean_score"] == 0.82
