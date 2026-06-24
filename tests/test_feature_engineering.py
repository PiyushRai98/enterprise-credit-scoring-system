"""Tests for feature engineering module."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_engineering import create_application_features, get_engineered_feature_names


@pytest.fixture
def sample_application():
    """Create sample application data."""
    np.random.seed(42)
    n = 50
    return pd.DataFrame({
        "SK_ID_CURR": range(n),
        "TARGET": np.random.randint(0, 2, n),
        "AMT_INCOME_TOTAL": np.random.uniform(50000, 500000, n),
        "AMT_CREDIT": np.random.uniform(100000, 2000000, n),
        "AMT_ANNUITY": np.random.uniform(5000, 50000, n),
        "AMT_GOODS_PRICE": np.random.uniform(80000, 1500000, n),
        "DAYS_BIRTH": np.random.randint(-25000, -7000, n),
        "DAYS_EMPLOYED": np.random.randint(-5000, 0, n),
        "DAYS_REGISTRATION": np.random.randint(-10000, 0, n),
        "DAYS_ID_PUBLISH": np.random.randint(-6000, 0, n),
        "CNT_FAM_MEMBERS": np.random.randint(1, 6, n),
        "FLAG_OWN_CAR": np.random.choice(["Y", "N"], n),
        "FLAG_OWN_REALTY": np.random.choice(["Y", "N"], n),
        "EXT_SOURCE_1": np.random.uniform(0, 1, n),
        "EXT_SOURCE_2": np.random.uniform(0, 1, n),
        "EXT_SOURCE_3": np.random.uniform(0, 1, n),
        "FLAG_MOBIL": np.random.randint(0, 2, n),
        "FLAG_EMP_PHONE": np.random.randint(0, 2, n),
        "FLAG_WORK_PHONE": np.random.randint(0, 2, n),
        "FLAG_CONT_MOBILE": np.random.randint(0, 2, n),
        "FLAG_PHONE": np.random.randint(0, 2, n),
        "FLAG_EMAIL": np.random.randint(0, 2, n),
        "FLAG_DOCUMENT_3": np.random.randint(0, 2, n),
        "FLAG_DOCUMENT_6": np.random.randint(0, 2, n),
        "FLAG_DOCUMENT_8": np.random.randint(0, 2, n),
        "OBS_30_CNT_SOCIAL_CIRCLE": np.random.randint(0, 5, n),
        "DEF_30_CNT_SOCIAL_CIRCLE": np.random.randint(0, 3, n),
        "OBS_60_CNT_SOCIAL_CIRCLE": np.random.randint(0, 5, n),
        "DEF_60_CNT_SOCIAL_CIRCLE": np.random.randint(0, 3, n),
        "AMT_REQ_CREDIT_BUREAU_HOUR": np.random.randint(0, 3, n),
        "AMT_REQ_CREDIT_BUREAU_DAY": np.random.randint(0, 3, n),
        "AMT_REQ_CREDIT_BUREAU_WEEK": np.random.randint(0, 5, n),
        "AMT_REQ_CREDIT_BUREAU_MON": np.random.randint(0, 10, n),
        "AMT_REQ_CREDIT_BUREAU_QRT": np.random.randint(0, 5, n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": np.random.randint(0, 10, n),
    })


class TestApplicationFeatures:
    """Tests for create_application_features function."""
    
    def test_creates_age_years(self, sample_application):
        """Test AGE_YEARS feature creation."""
        result = create_application_features(sample_application)
        assert "AGE_YEARS" in result.columns
        assert result["AGE_YEARS"].min() > 0
        assert result["AGE_YEARS"].max() < 100
    
    def test_creates_years_employed(self, sample_application):
        """Test YEARS_EMPLOYED feature creation."""
        result = create_application_features(sample_application)
        assert "YEARS_EMPLOYED" in result.columns
        assert result["YEARS_EMPLOYED"].min() >= 0
    
    def test_creates_financial_ratios(self, sample_application):
        """Test financial ratio features."""
        result = create_application_features(sample_application)
        
        assert "DEBT_TO_INCOME" in result.columns
        assert "ANNUITY_TO_INCOME" in result.columns
        assert "CREDIT_TO_INCOME" in result.columns
        assert "CREDIT_TO_ANNUITY" in result.columns
        assert "INCOME_PER_FAMILY_MEMBER" in result.columns
        
        # Ratios should be positive
        assert (result["DEBT_TO_INCOME"] >= 0).all()
        assert (result["INCOME_PER_FAMILY_MEMBER"] > 0).all()
    
    def test_creates_stability_score(self, sample_application):
        """Test employment stability score."""
        result = create_application_features(sample_application)
        assert "EMPLOYMENT_STABILITY_SCORE" in result.columns
        assert result["EMPLOYMENT_STABILITY_SCORE"].between(0, 1).all()
    
    def test_creates_asset_score(self, sample_application):
        """Test asset score creation."""
        result = create_application_features(sample_application)
        assert "ASSET_SCORE" in result.columns
        assert result["ASSET_SCORE"].isin([0, 1, 2]).all()
    
    def test_creates_ext_source_features(self, sample_application):
        """Test external source features."""
        result = create_application_features(sample_application)
        assert "EXT_SOURCE_MEAN" in result.columns
        assert "EXT_SOURCE_STD" in result.columns
        assert "EXT_SOURCE_1_x_2" in result.columns
    
    def test_no_infinities(self, sample_application):
        """Test that output has no infinity values."""
        result = create_application_features(sample_application)
        num_cols = result.select_dtypes(include=[np.number]).columns
        assert not np.isinf(result[num_cols].values).any()
    
    def test_preserves_original_columns(self, sample_application):
        """Test that original columns are preserved."""
        result = create_application_features(sample_application)
        assert "SK_ID_CURR" in result.columns
        assert "TARGET" in result.columns
        assert "AMT_INCOME_TOTAL" in result.columns
    
    def test_more_columns_than_input(self, sample_application):
        """Test that features are actually added."""
        result = create_application_features(sample_application)
        assert len(result.columns) > len(sample_application.columns)


class TestFeatureNames:
    """Tests for get_engineered_feature_names."""
    
    def test_returns_list(self):
        """Test that function returns a list."""
        names = get_engineered_feature_names()
        assert isinstance(names, list)
        assert len(names) > 0
    
    def test_contains_required_features(self):
        """Test that all mandatory features are listed."""
        names = get_engineered_feature_names()
        required = [
            "AGE_YEARS", "YEARS_EMPLOYED", "DEBT_TO_INCOME",
            "ANNUITY_TO_INCOME", "CREDIT_TO_INCOME", "CREDIT_TO_ANNUITY",
            "INCOME_PER_FAMILY_MEMBER", "EMPLOYMENT_STABILITY_SCORE",
            "ASSET_SCORE", "HOME_OWNERSHIP_SCORE",
        ]
        for feat in required:
            assert feat in names, f"Missing required feature: {feat}"
