"""Tests for utility functions."""

import pytest
import numpy as np
import pandas as pd
import json

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    reduce_memory_usage,
    save_artifact,
    load_artifact,
    save_metrics,
    load_metrics,
    get_feature_names,
    get_logger,
)


class TestReduceMemoryUsage:
    """Tests for reduce_memory_usage."""

    def test_does_not_mutate_input(self):
        """Input DataFrame should not be modified."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
        original_dtypes = df.dtypes.copy()
        _ = reduce_memory_usage(df, verbose=False)
        assert df.dtypes.equals(original_dtypes)

    def test_reduces_memory(self):
        """Output should use less memory than input."""
        np.random.seed(42)
        df = pd.DataFrame({
            "int_col": np.random.randint(0, 100, 1000),
            "float_col": np.random.uniform(0, 1, 1000),
        })
        result = reduce_memory_usage(df, verbose=False)
        assert result.memory_usage(deep=True).sum() <= df.memory_usage(deep=True).sum()

    def test_preserves_values(self):
        """Values should be numerically equivalent after downcasting."""
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1.5, 2.5, 3.5, 4.5, 5.5]})
        result = reduce_memory_usage(df, verbose=False)
        np.testing.assert_array_almost_equal(result["a"].values, df["a"].values)
        np.testing.assert_array_almost_equal(result["b"].values, df["b"].values, decimal=5)

    def test_handles_object_columns(self):
        """Object columns should be left unchanged."""
        df = pd.DataFrame({"text": ["a", "b", "c"], "num": [1, 2, 3]})
        result = reduce_memory_usage(df, verbose=False)
        assert result["text"].dtype == object


class TestArtifacts:
    """Tests for save/load artifact functions."""

    def test_save_and_load_roundtrip(self, tmp_path):
        """Saved artifact should load identically."""
        data = {"key": "value", "list": [1, 2, 3]}
        path = tmp_path / "test.joblib"
        save_artifact(data, path, "test")
        loaded = load_artifact(path)
        assert loaded == data

    def test_save_creates_parent_dirs(self, tmp_path):
        """Save should create parent directories if needed."""
        path = tmp_path / "sub" / "dir" / "artifact.joblib"
        save_artifact(42, path)
        assert path.exists()


class TestMetrics:
    """Tests for save/load metrics."""

    def test_metrics_roundtrip(self, tmp_path):
        """Saved metrics should load identically."""
        metrics = {"roc_auc": 0.85, "f1": 0.72}
        path = tmp_path / "metrics.json"
        save_metrics(metrics, path)
        loaded = load_metrics(path)
        assert loaded == metrics

    def test_metrics_file_is_valid_json(self, tmp_path):
        """Saved file should be valid JSON."""
        metrics = {"accuracy": 0.9}
        path = tmp_path / "m.json"
        save_metrics(metrics, path)
        with open(path) as f:
            parsed = json.load(f)
        assert parsed["accuracy"] == 0.9


class TestGetFeatureNames:
    """Tests for get_feature_names."""

    def test_excludes_target_and_id(self):
        """Should exclude TARGET and SK_ID_CURR by default."""
        df = pd.DataFrame({
            "SK_ID_CURR": [1, 2],
            "TARGET": [0, 1],
            "feature_1": [1.0, 2.0],
            "feature_2": [3.0, 4.0],
        })
        names = get_feature_names(df)
        assert "SK_ID_CURR" not in names
        assert "TARGET" not in names
        assert "feature_1" in names
        assert "feature_2" in names

    def test_custom_exclude(self):
        """Should respect custom exclude list."""
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        names = get_feature_names(df, exclude_cols=["a"])
        assert "a" not in names
        assert "b" in names


class TestLogger:
    """Tests for get_logger."""

    def test_returns_logger(self):
        """Should return a logging.Logger instance."""
        import logging
        log = get_logger("test")
        assert isinstance(log, logging.Logger)

    def test_same_name_same_logger(self):
        """Same name should return same logger instance."""
        log1 = get_logger("mylogger")
        log2 = get_logger("mylogger")
        assert log1 is log2
