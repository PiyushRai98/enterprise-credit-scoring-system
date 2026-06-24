"""
Data loading module for Credit Risk Scoring Platform.
Handles loading all raw data files with memory optimization.
"""

import pandas as pd
from typing import Dict, Optional, Tuple

from src.config import (
    APPLICATION_TRAIN, APPLICATION_TEST, BUREAU, BUREAU_BALANCE,
    PREVIOUS_APPLICATION, POS_CASH_BALANCE, INSTALLMENTS_PAYMENTS,
    CREDIT_CARD_BALANCE, COLUMNS_DESCRIPTION, TRAIN_FEATURES, TEST_FEATURES,
    TARGET_COL, ID_COL,
)
from src.utils import get_logger, timer, reduce_memory_usage

logger = get_logger(__name__)


@timer
def load_application_train(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load the main training application data."""
    df = pd.read_csv(APPLICATION_TRAIN, nrows=nrows)
    logger.info(f"Loaded application_train: {df.shape}")
    return df


@timer
def load_application_test(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load the main test application data."""
    df = pd.read_csv(APPLICATION_TEST, nrows=nrows)
    logger.info(f"Loaded application_test: {df.shape}")
    return df


@timer
def load_bureau(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load bureau data (credit bureau records)."""
    df = pd.read_csv(BUREAU, nrows=nrows)
    logger.info(f"Loaded bureau: {df.shape}")
    return df


@timer
def load_bureau_balance(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load bureau balance data (monthly bureau records)."""
    df = pd.read_csv(BUREAU_BALANCE, nrows=nrows)
    logger.info(f"Loaded bureau_balance: {df.shape}")
    return df


@timer
def load_previous_application(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load previous application data."""
    df = pd.read_csv(PREVIOUS_APPLICATION, nrows=nrows)
    logger.info(f"Loaded previous_application: {df.shape}")
    return df


@timer
def load_pos_cash_balance(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load POS and cash loan balance data."""
    df = pd.read_csv(POS_CASH_BALANCE, nrows=nrows)
    logger.info(f"Loaded POS_CASH_balance: {df.shape}")
    return df


@timer
def load_installments_payments(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load installment payments data."""
    df = pd.read_csv(INSTALLMENTS_PAYMENTS, nrows=nrows)
    logger.info(f"Loaded installments_payments: {df.shape}")
    return df


@timer
def load_credit_card_balance(nrows: Optional[int] = None) -> pd.DataFrame:
    """Load credit card balance data."""
    df = pd.read_csv(CREDIT_CARD_BALANCE, nrows=nrows)
    logger.info(f"Loaded credit_card_balance: {df.shape}")
    return df


def load_columns_description() -> pd.DataFrame:
    """Load column descriptions for data dictionary."""
    try:
        df = pd.read_csv(COLUMNS_DESCRIPTION, encoding="latin1")
        return df
    except Exception:
        try:
            df = pd.read_csv(COLUMNS_DESCRIPTION, encoding="utf-8")
            return df
        except Exception as e:
            logger.warning(f"Could not load columns description: {e}")
            return pd.DataFrame()


@timer
def load_all_raw_data(nrows: Optional[int] = None, optimize_memory: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load all raw data files into a dictionary.
    
    Args:
        nrows: Number of rows to load (None for all)
        optimize_memory: Whether to reduce memory usage
        
    Returns:
        Dictionary with dataset names as keys and DataFrames as values
    """
    datasets = {
        "application_train": load_application_train(nrows),
        "application_test": load_application_test(nrows),
        "bureau": load_bureau(nrows),
        "bureau_balance": load_bureau_balance(nrows),
        "previous_application": load_previous_application(nrows),
        "pos_cash_balance": load_pos_cash_balance(nrows),
        "installments_payments": load_installments_payments(nrows),
        "credit_card_balance": load_credit_card_balance(nrows),
    }
    
    if optimize_memory:
        for name, df in datasets.items():
            datasets[name] = reduce_memory_usage(df, verbose=False)
        logger.info("Memory optimization complete for all datasets")
    
    return datasets


def load_processed_features() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed train and test feature files."""
    train = pd.read_parquet(TRAIN_FEATURES)
    test = pd.read_parquet(TEST_FEATURES)
    logger.info(f"Loaded processed features - Train: {train.shape}, Test: {test.shape}")
    return train, test


def get_train_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features and target."""
    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
    return X, y
