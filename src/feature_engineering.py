"""
Feature Engineering module for Credit Risk Scoring Platform.
Creates domain-specific features from application data.
"""

import numpy as np
import pandas as pd
from typing import List

from src.config import TARGET_COL, ID_COL
from src.utils import get_logger, timer

logger = get_logger(__name__)


@timer
def create_application_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features from the main application table.
    
    Features include age, employment, financial ratios, and domain scores.
    
    Args:
        df: Application DataFrame (train or test)
        
    Returns:
        DataFrame with additional engineered features
    """
    df = df.copy()
    
    # ============================================================
    # AGE & EMPLOYMENT FEATURES
    # ============================================================
    # Convert negative days to positive years
    df["AGE_YEARS"] = (-df["DAYS_BIRTH"]) / 365.25
    df["YEARS_EMPLOYED"] = (-df["DAYS_EMPLOYED"]) / 365.25
    # Handle anomaly where DAYS_EMPLOYED = 365243 (not employed)
    df.loc[df["DAYS_EMPLOYED"] > 0, "YEARS_EMPLOYED"] = 0
    
    df["YEARS_REGISTRATION"] = (-df["DAYS_REGISTRATION"]) / 365.25 if "DAYS_REGISTRATION" in df.columns else 0
    df["YEARS_ID_PUBLISH"] = (-df["DAYS_ID_PUBLISH"]) / 365.25 if "DAYS_ID_PUBLISH" in df.columns else 0
    
    # ============================================================
    # FINANCIAL RATIOS
    # ============================================================
    # Core ratios
    df["DEBT_TO_INCOME"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / (df["AMT_GOODS_PRICE"] + 1)
    df["CREDIT_TO_ANNUITY"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)
    df["INCOME_PER_FAMILY_MEMBER"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + 1)
    
    # Additional financial features
    df["GOODS_TO_CREDIT"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1)
    df["CREDIT_GOODS_DIFF"] = df["AMT_CREDIT"] - df["AMT_GOODS_PRICE"]
    df["INCOME_TO_ANNUITY_RATIO"] = df["AMT_INCOME_TOTAL"] / (df["AMT_ANNUITY"] + 1)
    df["ANNUITY_TO_CREDIT"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)
    df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)
    
    # ============================================================
    # EMPLOYMENT STABILITY
    # ============================================================
    df["EMPLOYMENT_STABILITY_SCORE"] = df["YEARS_EMPLOYED"] / (df["AGE_YEARS"] + 1)
    df["EMPLOYMENT_TO_REGISTRATION"] = (
        df["YEARS_EMPLOYED"] / (df["YEARS_REGISTRATION"] + 1)
        if "YEARS_REGISTRATION" in df.columns else 0
    )
    
    # ============================================================
    # ASSET & OWNERSHIP SCORES
    # ============================================================
    df["FLAG_OWN_CAR_NUM"] = (df["FLAG_OWN_CAR"] == "Y").astype(int)
    df["FLAG_OWN_REALTY_NUM"] = (df["FLAG_OWN_REALTY"] == "Y").astype(int)
    df["ASSET_SCORE"] = df["FLAG_OWN_CAR_NUM"] + df["FLAG_OWN_REALTY_NUM"]
    df["HOME_OWNERSHIP_SCORE"] = df["FLAG_OWN_REALTY_NUM"]
    
    # ============================================================
    # EXTERNAL SOURCE FEATURES
    # ============================================================
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    available_ext = [c for c in ext_cols if c in df.columns]
    
    if available_ext:
        df["EXT_SOURCE_MEAN"] = df[available_ext].mean(axis=1)
        df["EXT_SOURCE_STD"] = df[available_ext].std(axis=1)
        df["EXT_SOURCE_MIN"] = df[available_ext].min(axis=1)
        df["EXT_SOURCE_MAX"] = df[available_ext].max(axis=1)
        df["EXT_SOURCE_PROD"] = df[available_ext].prod(axis=1)
        
        # Interaction features
        if "EXT_SOURCE_1" in df.columns and "EXT_SOURCE_2" in df.columns:
            df["EXT_SOURCE_1_x_2"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"]
        if "EXT_SOURCE_2" in df.columns and "EXT_SOURCE_3" in df.columns:
            df["EXT_SOURCE_2_x_3"] = df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
        if "EXT_SOURCE_1" in df.columns and "EXT_SOURCE_3" in df.columns:
            df["EXT_SOURCE_1_x_3"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_3"]
    
    # ============================================================
    # AGE BINS & INTERACTIONS
    # ============================================================
    df["AGE_INCOME_INTERACTION"] = df["AGE_YEARS"] * df["AMT_INCOME_TOTAL"]
    df["AGE_EMPLOYED_INTERACTION"] = df["AGE_YEARS"] * df["YEARS_EMPLOYED"]
    
    # ============================================================
    # CONTACT & DOCUMENT FLAGS
    # ============================================================
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)
    
    contact_cols = [
        "FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
    ]
    available_contact = [c for c in contact_cols if c in df.columns]
    if available_contact:
        df["CONTACT_COUNT"] = df[available_contact].sum(axis=1)
    
    # ============================================================
    # SOCIAL CIRCLE FEATURES
    # ============================================================
    social_cols = [
        "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
    ]
    available_social = [c for c in social_cols if c in df.columns]
    if len(available_social) >= 4:
        df["DEFAULT_RATE_SOCIAL_30"] = (
            df["DEF_30_CNT_SOCIAL_CIRCLE"] / (df["OBS_30_CNT_SOCIAL_CIRCLE"] + 1)
        )
        df["DEFAULT_RATE_SOCIAL_60"] = (
            df["DEF_60_CNT_SOCIAL_CIRCLE"] / (df["OBS_60_CNT_SOCIAL_CIRCLE"] + 1)
        )
    
    # ============================================================
    # CREDIT BUREAU INQUIRY FEATURES
    # ============================================================
    bureau_req_cols = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    if bureau_req_cols:
        df["TOTAL_BUREAU_INQUIRIES"] = df[bureau_req_cols].sum(axis=1)
    
    # Replace infinities with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    n_new_features = len(df.columns) - 122  # approx original column count
    logger.info(f"Created {n_new_features} new application features. Total columns: {len(df.columns)}")
    
    return df


def get_engineered_feature_names() -> List[str]:
    """Return list of all engineered feature names."""
    return [
        "AGE_YEARS", "YEARS_EMPLOYED", "YEARS_REGISTRATION", "YEARS_ID_PUBLISH",
        "DEBT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_INCOME",
        "CREDIT_TO_ANNUITY", "INCOME_PER_FAMILY_MEMBER",
        "GOODS_TO_CREDIT", "CREDIT_GOODS_DIFF", "INCOME_TO_ANNUITY_RATIO",
        "ANNUITY_TO_CREDIT", "PAYMENT_RATE",
        "EMPLOYMENT_STABILITY_SCORE", "EMPLOYMENT_TO_REGISTRATION",
        "FLAG_OWN_CAR_NUM", "FLAG_OWN_REALTY_NUM", "ASSET_SCORE", "HOME_OWNERSHIP_SCORE",
        "EXT_SOURCE_MEAN", "EXT_SOURCE_STD", "EXT_SOURCE_MIN", "EXT_SOURCE_MAX",
        "EXT_SOURCE_PROD", "EXT_SOURCE_1_x_2", "EXT_SOURCE_2_x_3", "EXT_SOURCE_1_x_3",
        "AGE_INCOME_INTERACTION", "AGE_EMPLOYED_INTERACTION",
        "DOCUMENT_COUNT", "CONTACT_COUNT",
        "DEFAULT_RATE_SOCIAL_30", "DEFAULT_RATE_SOCIAL_60",
        "TOTAL_BUREAU_INQUIRIES",
    ]
