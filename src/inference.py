"""
Inference module for Credit Risk Scoring Platform.
Handles model loading and prediction serving.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any
from pathlib import Path

from src.config import MODELS_DIR, RISK_THRESHOLDS, ID_COL
from src.preprocessing import DataPreprocessor
from src.feature_engineering import create_application_features
from src.utils import get_logger, load_artifact

logger = get_logger(__name__)


class CreditRiskPredictor:
    """
    Production inference pipeline for credit risk scoring.
    Loads trained model and preprocessor for real-time predictions.
    """
    
    def __init__(
        self,
        model_path: Optional[Path] = None,
        preprocessor_path: Optional[Path] = None,
    ):
        """
        Initialize predictor with model and preprocessor.
        
        Args:
            model_path: Path to saved model
            preprocessor_path: Path to saved preprocessor
        """
        if model_path is None:
            # Find best model
            model_files = list(MODELS_DIR.glob("best_*.joblib"))
            if model_files:
                model_path = model_files[0]
            else:
                raise FileNotFoundError("No trained model found in models/ directory")
        
        if preprocessor_path is None:
            preprocessor_path = MODELS_DIR / "transformers" / "preprocessor.joblib"
        
        self.model = load_artifact(model_path)
        
        # Preprocessor is optional (features may already be processed)
        if preprocessor_path.exists():
            self.preprocessor = load_artifact(preprocessor_path)
        else:
            self.preprocessor = None
        
        self.model_path = model_path
        logger.info(f"Loaded model from {model_path}")
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get default probability predictions.
        
        Args:
            X: Feature DataFrame (preprocessed)
            
        Returns:
            Array of default probabilities
        """
        return self.model.predict_proba(X)[:, 1]
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Get binary predictions.
        
        Args:
            X: Feature DataFrame
            threshold: Classification threshold
            
        Returns:
            Binary predictions
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def predict_with_explanation(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Get predictions with risk categories and confidence scores.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with predictions, risk categories, and confidence
        """
        proba = self.predict_proba(X)
        
        results = pd.DataFrame({
            "default_probability": proba,
            "risk_category": [self._categorize_risk(p) for p in proba],
            "confidence_score": [self._compute_confidence(p) for p in proba],
            "recommendation": [self._get_recommendation(p) for p in proba],
        })
        
        if ID_COL in X.columns:
            results[ID_COL] = X[ID_COL].values
        
        return results
    
    def predict_single(self, applicant_data: Dict) -> Dict:
        """
        Predict for a single applicant (e.g., from dashboard input).
        
        Args:
            applicant_data: Dictionary of applicant features
            
        Returns:
            Prediction result dictionary
            
        Raises:
            ValueError: If required features cannot be constructed
        """
        # Convert to DataFrame
        X = pd.DataFrame([applicant_data])
        
        # Apply feature engineering
        X = create_application_features(X)
        
        # Remove non-feature columns
        drop_cols = [ID_COL, "TARGET"]
        X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors="ignore")
        
        # Drop object columns (model expects numeric)
        cat_cols = X.select_dtypes(include="object").columns.tolist()
        X = X.drop(columns=cat_cols, errors="ignore")
        
        # Handle inf/nan
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Ensure all expected features are present
        if hasattr(self.model, "feature_names_in_"):
            expected_features = list(self.model.feature_names_in_)
            for feat in expected_features:
                if feat not in X.columns:
                    X[feat] = 0
            X = X[expected_features]
        
        # Get prediction
        proba = float(self.model.predict_proba(X)[:, 1][0])
        
        return {
            "default_probability": proba,
            "risk_category": self._categorize_risk(proba),
            "confidence_score": self._compute_confidence(proba),
            "recommendation": self._get_recommendation(proba),
        }
    
    @staticmethod
    def _categorize_risk(probability: float) -> str:
        """Categorize risk level based on probability."""
        if probability < RISK_THRESHOLDS["low"]:
            return "Low Risk"
        elif probability < RISK_THRESHOLDS["medium"]:
            return "Medium Risk"
        else:
            return "High Risk"
    
    @staticmethod
    def _compute_confidence(probability: float) -> float:
        """Compute confidence score (distance from decision boundary)."""
        return abs(probability - 0.5) * 2  # Ranges from 0 to 1
    
    @staticmethod
    def _get_recommendation(probability: float) -> str:
        """Get lending recommendation based on risk."""
        if probability < 0.2:
            return "APPROVE - Low default risk"
        elif probability < 0.4:
            return "APPROVE WITH CONDITIONS - Moderate risk, consider higher interest rate"
        elif probability < 0.6:
            return "REVIEW REQUIRED - Elevated risk, manual review recommended"
        elif probability < 0.8:
            return "LIKELY DECLINE - High default risk"
        else:
            return "DECLINE - Very high default risk"


def batch_predict(
    model_path: Path,
    data_path: Path,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Run batch predictions on a dataset.
    
    Args:
        model_path: Path to trained model
        data_path: Path to input data (parquet or csv)
        output_path: Path to save predictions
        
    Returns:
        DataFrame with predictions
    """
    predictor = CreditRiskPredictor(model_path=model_path)
    
    # Load data
    if str(data_path).endswith(".parquet"):
        data = pd.read_parquet(data_path)
    else:
        data = pd.read_csv(data_path)
    
    # Get feature columns
    drop_cols = [ID_COL, "TARGET"]
    X = data.drop(columns=[c for c in drop_cols if c in data.columns], errors="ignore")
    
    # Predict
    results = predictor.predict_with_explanation(X)
    
    if ID_COL in data.columns:
        results[ID_COL] = data[ID_COL].values
    
    # Save
    if output_path:
        results.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")
    
    return results
