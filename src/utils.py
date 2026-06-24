"""
Utility functions for the Credit Risk Scoring Platform.
"""

import logging
import time
import json
from pathlib import Path
from functools import wraps
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import joblib

from src.config import LOG_LEVEL, LOG_FORMAT


def get_logger(name: str) -> logging.Logger:
    """Create and configure a logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    return logger


def timer(func):
    """Decorator to measure function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} executed in {elapsed:.2f}s")
        return result
    return wrapper


def reduce_memory_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Reduce memory usage of a DataFrame by downcasting numeric types.
    
    Args:
        df: Input DataFrame
        verbose: Whether to print memory reduction info
        
    Returns:
        New DataFrame with optimized memory usage (input is not mutated)
    """
    df = df.copy()
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object and str(col_type) != "category":
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type).startswith("int"):
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    if verbose:
        logger = get_logger(__name__)
        reduction = 100 * (start_mem - end_mem) / start_mem
        logger.info(f"Memory reduced from {start_mem:.2f}MB to {end_mem:.2f}MB ({reduction:.1f}% reduction)")
    
    return df


def save_artifact(obj: Any, path: Path, artifact_type: str = "model") -> None:
    """
    Save an artifact (model, transformer, etc.) to disk.
    
    Args:
        obj: Object to save
        path: File path
        artifact_type: Type of artifact for logging
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger = get_logger(__name__)
    logger.info(f"Saved {artifact_type} to {path}")


def load_artifact(path: Path) -> Any:
    """Load a saved artifact from disk."""
    return joblib.load(path)


def save_metrics(metrics: Dict[str, float], path: Path) -> None:
    """Save metrics dictionary to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)


def load_metrics(path: Path) -> Dict[str, float]:
    """Load metrics from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def get_feature_names(df: pd.DataFrame, exclude_cols: Optional[list] = None) -> list:
    """Get feature column names excluding specified columns."""
    from src.config import TARGET_COL, ID_COL
    
    if exclude_cols is None:
        exclude_cols = [TARGET_COL, ID_COL]
    return [col for col in df.columns if col not in exclude_cols]


def create_submission(predictions: np.ndarray, test_ids: pd.Series, path: Path) -> pd.DataFrame:
    """Create a submission DataFrame."""
    submission = pd.DataFrame({
        "SK_ID_CURR": test_ids,
        "TARGET": predictions,
    })
    submission.to_csv(path, index=False)
    return submission
