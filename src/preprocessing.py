"""
Preprocessing module for Credit Risk Scoring Platform.
Handles missing values, outliers, scaling, and encoding.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from category_encoders import TargetEncoder

from src.config import (
    IQR_MULTIPLIER, WINSORIZE_LIMITS, MODELS_DIR,
    LOW_CARDINALITY_THRESHOLD, TARGET_COL, ID_COL,
)
from src.utils import get_logger, timer, save_artifact, load_artifact

logger = get_logger(__name__)

TRANSFORMERS_DIR = MODELS_DIR / "transformers"
TRANSFORMERS_DIR.mkdir(parents=True, exist_ok=True)


class DataPreprocessor:
    """
    Production-grade data preprocessor with fit/transform API.
    Handles imputation, outlier treatment, scaling, and encoding.
    """
    
    def __init__(self):
        self.numerical_imputer = None
        self.categorical_imputer = None
        self.scaler = None
        self.ohe_encoder = None
        self.target_encoder = None
        self.numerical_cols = []
        self.categorical_cols = []
        self.low_cardinality_cols = []
        self.high_cardinality_cols = []
        self.outlier_bounds = {}
        self.is_fitted = False
    
    def _identify_column_types(self, df: pd.DataFrame) -> None:
        """Identify numerical and categorical columns."""
        exclude = [TARGET_COL, ID_COL]
        self.numerical_cols = [
            col for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude
        ]
        self.categorical_cols = [
            col for col in df.select_dtypes(include=["object", "category"]).columns
            if col not in exclude
        ]
        
        # Classify categorical by cardinality
        self.low_cardinality_cols = [
            col for col in self.categorical_cols
            if df[col].nunique() <= LOW_CARDINALITY_THRESHOLD
        ]
        self.high_cardinality_cols = [
            col for col in self.categorical_cols
            if df[col].nunique() > LOW_CARDINALITY_THRESHOLD
        ]
        
        logger.info(
            f"Column types: {len(self.numerical_cols)} numerical, "
            f"{len(self.low_cardinality_cols)} low-cardinality categorical, "
            f"{len(self.high_cardinality_cols)} high-cardinality categorical"
        )
    
    @timer
    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> "DataPreprocessor":
        """
        Fit all preprocessing transformers on training data.
        
        Args:
            df: Training DataFrame
            y: Target variable (required for target encoding)
            
        Returns:
            self
        """
        self._identify_column_types(df)
        
        # Fit numerical imputer (median)
        if self.numerical_cols:
            self.numerical_imputer = SimpleImputer(strategy="median")
            self.numerical_imputer.fit(df[self.numerical_cols])
        
        # Fit categorical imputer (most frequent)
        if self.categorical_cols:
            self.categorical_imputer = SimpleImputer(strategy="most_frequent")
            self.categorical_imputer.fit(df[self.categorical_cols])
        
        # Compute outlier bounds using IQR
        self._compute_outlier_bounds(df)
        
        # Fit scaler on imputed + outlier-treated data
        if self.numerical_cols:
            df_num = pd.DataFrame(
                self.numerical_imputer.transform(df[self.numerical_cols]),
                columns=self.numerical_cols,
                index=df.index,
            )
            df_num = self._apply_outlier_treatment(df_num)
            self.scaler = StandardScaler()
            self.scaler.fit(df_num)
        
        # Fit one-hot encoder for low cardinality
        if self.low_cardinality_cols:
            df_cat = pd.DataFrame(
                self.categorical_imputer.transform(df[self.categorical_cols]),
                columns=self.categorical_cols,
                index=df.index,
            )
            self.ohe_encoder = OneHotEncoder(
                sparse_output=False,
                handle_unknown="ignore",
                drop="if_binary",
            )
            self.ohe_encoder.fit(df_cat[self.low_cardinality_cols])
        
        # Fit target encoder for high cardinality
        # NOTE: Target encoding is inherently leaky when applied before CV.
        # category_encoders.TargetEncoder uses internal CV (default 5-fold) 
        # with smoothing to mitigate this. For production, this encoder is
        # fitted on the full training set and applied to new data.
        if self.high_cardinality_cols and y is not None:
            df_cat = pd.DataFrame(
                self.categorical_imputer.transform(df[self.categorical_cols]),
                columns=self.categorical_cols,
                index=df.index,
            )
            self.target_encoder = TargetEncoder(
                cols=self.high_cardinality_cols,
                smoothing=1.0,  # Regularization to reduce overfitting
            )
            self.target_encoder.fit(df_cat[self.high_cardinality_cols], y)
        
        self.is_fitted = True
        logger.info("Preprocessor fitted successfully")
        return self
    
    @timer
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessors.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        result_parts = []
        
        # Process numerical columns
        if self.numerical_cols:
            cols_present = [c for c in self.numerical_cols if c in df.columns]
            df_num = pd.DataFrame(
                self.numerical_imputer.transform(df[cols_present]),
                columns=cols_present,
                index=df.index,
            )
            df_num = self._apply_outlier_treatment(df_num)
            df_num = pd.DataFrame(
                self.scaler.transform(df_num),
                columns=cols_present,
                index=df.index,
            )
            result_parts.append(df_num)
        
        # Process categorical columns
        if self.categorical_cols:
            cols_present = [c for c in self.categorical_cols if c in df.columns]
            df_cat = pd.DataFrame(
                self.categorical_imputer.transform(df[cols_present]),
                columns=cols_present,
                index=df.index,
            )
            
            # One-hot encode low cardinality
            if self.low_cardinality_cols:
                low_card_present = [c for c in self.low_cardinality_cols if c in cols_present]
                if low_card_present:
                    ohe_result = self.ohe_encoder.transform(df_cat[low_card_present])
                    ohe_cols = self.ohe_encoder.get_feature_names_out(low_card_present)
                    df_ohe = pd.DataFrame(ohe_result, columns=ohe_cols, index=df.index)
                    result_parts.append(df_ohe)
            
            # Target encode high cardinality
            if self.high_cardinality_cols:
                high_card_present = [c for c in self.high_cardinality_cols if c in cols_present]
                if high_card_present:
                    if self.target_encoder is not None:
                        df_te = self.target_encoder.transform(df_cat[high_card_present])
                        result_parts.append(df_te)
        
        # Preserve ID column if present
        result = pd.concat(result_parts, axis=1)
        if ID_COL in df.columns:
            result[ID_COL] = df[ID_COL].values
        if TARGET_COL in df.columns:
            result[TARGET_COL] = df[TARGET_COL].values
        
        logger.info(f"Transformed data shape: {result.shape}")
        return result
    
    def fit_transform(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(df, y)
        return self.transform(df)
    
    def _compute_outlier_bounds(self, df: pd.DataFrame) -> None:
        """Compute IQR-based outlier bounds for numerical columns."""
        for col in self.numerical_cols:
            if col not in df.columns:
                continue
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - IQR_MULTIPLIER * IQR
            upper = Q3 + IQR_MULTIPLIER * IQR
            self.outlier_bounds[col] = (lower, upper)
    
    def _apply_outlier_treatment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply winsorization (capping) to outliers."""
        df = df.copy()
        for col in df.columns:
            if col in self.outlier_bounds:
                lower, upper = self.outlier_bounds[col]
                df[col] = df[col].clip(lower=lower, upper=upper)
        return df
    
    def save(self, path: Optional[Path] = None) -> None:
        """Save the fitted preprocessor to disk."""
        if path is None:
            path = TRANSFORMERS_DIR / "preprocessor.joblib"
        save_artifact(self, path, "preprocessor")
    
    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DataPreprocessor":
        """Load a fitted preprocessor from disk."""
        if path is None:
            path = TRANSFORMERS_DIR / "preprocessor.joblib"
        return load_artifact(path)


def handle_anomalous_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle known anomalous values in Home Credit data.
    
    - DAYS_EMPLOYED: 365243 represents unemployed
    - DAYS_BIRTH: Convert to positive age
    """
    df = df.copy()
    
    # DAYS_EMPLOYED anomaly (365243 = not employed)
    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    
    return df
