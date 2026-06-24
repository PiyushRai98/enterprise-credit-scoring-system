"""Tests for preprocessing module."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import DataPreprocessor, handle_anomalous_values


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "SK_ID_CURR": range(n),
        "TARGET": np.random.randint(0, 2, n),
        "AMT_INCOME_TOTAL": np.random.uniform(50000, 500000, n),
        "AMT_CREDIT": np.random.uniform(100000, 2000000, n),
        "AMT_ANNUITY": np.random.uniform(5000, 50000, n),
        "DAYS_BIRTH": np.random.randint(-25000, -7000, n),
        "DAYS_EMPLOYED": np.random.choice(
            list(range(-5000, 0)) + [365243], n
        ),
        "EXT_SOURCE_1": np.random.uniform(0, 1, n),
        "EXT_SOURCE_2": np.random.uniform(0, 1, n),
        "NAME_CONTRACT_TYPE": np.random.choice(["Cash loans", "Revolving loans"], n),
        "CODE_GENDER": np.random.choice(["M", "F"], n),
        "ORGANIZATION_TYPE": np.random.choice(
            [f"Type_{i}" for i in range(15)], n
        ),
    })


@pytest.fixture
def preprocessor():
    """Create a preprocessor instance."""
    return DataPreprocessor()


class TestDataPreprocessor:
    """Tests for DataPreprocessor class."""
    
    def test_init(self, preprocessor):
        """Test preprocessor initialization."""
        assert preprocessor.is_fitted is False
        assert preprocessor.numerical_cols == []
        assert preprocessor.categorical_cols == []
    
    def test_fit(self, preprocessor, sample_data):
        """Test fitting the preprocessor."""
        y = sample_data["TARGET"]
        preprocessor.fit(sample_data, y)
        
        assert preprocessor.is_fitted is True
        assert len(preprocessor.numerical_cols) > 0
        assert len(preprocessor.categorical_cols) > 0
    
    def test_transform_before_fit_raises(self, preprocessor, sample_data):
        """Test that transform before fit raises error."""
        with pytest.raises(ValueError, match="must be fitted"):
            preprocessor.transform(sample_data)
    
    def test_fit_transform(self, preprocessor, sample_data):
        """Test fit_transform produces valid output."""
        y = sample_data["TARGET"]
        result = preprocessor.fit_transform(sample_data, y)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_data)
        # Should not have NaN in numerical columns after imputation
        num_cols = [c for c in result.columns if result[c].dtype in [np.float64, np.float32]]
        # NaN count should be significantly reduced
        assert result[num_cols].isnull().sum().sum() < sample_data.select_dtypes(include=[np.number]).isnull().sum().sum() + 1
    
    def test_column_type_identification(self, preprocessor, sample_data):
        """Test correct identification of column types."""
        preprocessor._identify_column_types(sample_data)
        
        assert "AMT_INCOME_TOTAL" in preprocessor.numerical_cols
        assert "NAME_CONTRACT_TYPE" in preprocessor.categorical_cols
        # ORGANIZATION_TYPE has 15 unique values > threshold of 10
        assert "ORGANIZATION_TYPE" in preprocessor.high_cardinality_cols
    
    def test_outlier_bounds(self, preprocessor, sample_data):
        """Test outlier bounds computation."""
        preprocessor._identify_column_types(sample_data)
        preprocessor._compute_outlier_bounds(sample_data)
        
        assert len(preprocessor.outlier_bounds) > 0
        for col, (lower, upper) in preprocessor.outlier_bounds.items():
            assert lower < upper
    
    def test_save_and_load(self, preprocessor, sample_data, tmp_path):
        """Test saving and loading preprocessor."""
        y = sample_data["TARGET"]
        preprocessor.fit(sample_data, y)
        
        save_path = tmp_path / "test_preprocessor.joblib"
        preprocessor.save(save_path)
        
        loaded = DataPreprocessor.load(save_path)
        assert loaded.is_fitted is True
        assert loaded.numerical_cols == preprocessor.numerical_cols


class TestAnomalousValues:
    """Tests for handle_anomalous_values function."""
    
    def test_days_employed_anomaly(self):
        """Test DAYS_EMPLOYED anomaly handling."""
        df = pd.DataFrame({
            "DAYS_EMPLOYED": [-1000, -2000, 365243, -500],
        })
        result = handle_anomalous_values(df)
        
        assert "DAYS_EMPLOYED_ANOMALY" in result.columns
        assert result["DAYS_EMPLOYED_ANOMALY"].sum() == 1
        assert pd.isna(result.loc[2, "DAYS_EMPLOYED"])
    
    def test_preserves_valid_values(self):
        """Test that valid values are preserved."""
        df = pd.DataFrame({
            "DAYS_EMPLOYED": [-1000, -2000, -3000],
        })
        result = handle_anomalous_values(df)
        
        assert result["DAYS_EMPLOYED"].equals(df["DAYS_EMPLOYED"])
        assert result["DAYS_EMPLOYED_ANOMALY"].sum() == 0
