"""Tests for inference module."""

import pytest
import numpy as np
import pandas as pd
import joblib

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.ensemble import RandomForestClassifier
from src.inference import CreditRiskPredictor


@pytest.fixture
def trained_model(tmp_path):
    """Create and save a trained model for testing."""
    np.random.seed(42)
    n = 200
    n_features = 10
    
    X = np.random.randn(n, n_features)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, model_path)
    
    return model_path, model, n_features


class TestCreditRiskPredictor:
    """Tests for CreditRiskPredictor class."""
    
    def test_predict_proba_shape(self, trained_model):
        model_path, model, n_features = trained_model
        predictor = CreditRiskPredictor(model_path=model_path)
        
        X = pd.DataFrame(np.random.randn(5, n_features))
        proba = predictor.predict_proba(X)
        
        assert len(proba) == 5
        assert all(0 <= p <= 1 for p in proba)
    
    def test_predict_binary(self, trained_model):
        model_path, model, n_features = trained_model
        predictor = CreditRiskPredictor(model_path=model_path)
        
        X = pd.DataFrame(np.random.randn(10, n_features))
        predictions = predictor.predict(X)
        
        assert all(p in [0, 1] for p in predictions)
    
    def test_predict_with_explanation(self, trained_model):
        model_path, model, n_features = trained_model
        predictor = CreditRiskPredictor(model_path=model_path)
        
        X = pd.DataFrame(np.random.randn(5, n_features))
        results = predictor.predict_with_explanation(X)
        
        assert "default_probability" in results.columns
        assert "risk_category" in results.columns
        assert "confidence_score" in results.columns
        assert "recommendation" in results.columns
        assert len(results) == 5
    
    def test_risk_categorization(self, trained_model):
        model_path, _, _ = trained_model
        predictor = CreditRiskPredictor(model_path=model_path)
        
        assert predictor._categorize_risk(0.1) == "Low Risk"
        assert predictor._categorize_risk(0.4) == "Medium Risk"
        assert predictor._categorize_risk(0.8) == "High Risk"
    
    def test_confidence_score(self, trained_model):
        model_path, _, _ = trained_model
        predictor = CreditRiskPredictor(model_path=model_path)
        
        # Confidence at 0.5 should be 0 (most uncertain)
        assert predictor._compute_confidence(0.5) == 0.0
        # Confidence at 0 or 1 should be 1 (most certain)
        assert predictor._compute_confidence(0.0) == 1.0
        assert predictor._compute_confidence(1.0) == 1.0
    
    def test_model_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            CreditRiskPredictor(model_path=tmp_path / "nonexistent.joblib")
