"""Tests for evaluation module."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import compute_metrics, plot_feature_importance


class TestComputeMetrics:
    """Tests for compute_metrics function."""

    def test_perfect_predictions(self):
        """Perfect predictions yield perfect scores."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0])
        metrics = compute_metrics(y_true, y_proba, threshold=0.5)

        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1_score"] == 1.0
        assert metrics["roc_auc"] == 1.0

    def test_random_predictions(self):
        """Random predictions yield ~0.5 AUC."""
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_proba = np.random.rand(1000)
        metrics = compute_metrics(y_true, y_proba)

        # AUC should be near 0.5 for random predictions
        assert 0.4 < metrics["roc_auc"] < 0.6

    def test_all_metrics_present(self):
        """All expected metric keys are returned."""
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([0.2, 0.8, 0.3, 0.7])
        metrics = compute_metrics(y_true, y_proba)

        expected_keys = [
            "accuracy", "precision", "recall", "f1_score",
            "roc_auc", "pr_auc", "threshold",
            "true_negatives", "false_positives",
            "false_negatives", "true_positives",
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"

    def test_confusion_matrix_sums_to_n(self):
        """Confusion matrix entries should sum to total samples."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.6, 0.4, 0.8, 0.9])
        metrics = compute_metrics(y_true, y_proba)

        total = (
            metrics["true_negatives"] + metrics["false_positives"]
            + metrics["false_negatives"] + metrics["true_positives"]
        )
        assert total == len(y_true)

    def test_threshold_affects_predictions(self):
        """Different thresholds produce different binary predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.3, 0.4, 0.6, 0.7])

        metrics_low = compute_metrics(y_true, y_proba, threshold=0.35)
        metrics_high = compute_metrics(y_true, y_proba, threshold=0.65)

        # Low threshold → more positives → higher recall
        assert metrics_low["recall"] >= metrics_high["recall"]

    def test_metrics_values_bounded(self):
        """All metrics should be in [0, 1]."""
        np.random.seed(123)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.random.rand(100)
        metrics = compute_metrics(y_true, y_proba)

        bounded_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
        for key in bounded_keys:
            assert 0 <= metrics[key] <= 1, f"{key} = {metrics[key]} out of bounds"


class TestPlotFeatureImportance:
    """Tests for plot_feature_importance function."""

    def test_returns_dataframe(self, tmp_path):
        """Should return a DataFrame with correct columns."""
        from sklearn.ensemble import RandomForestClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        feature_names = [f"feat_{i}" for i in range(5)]
        fi_df = plot_feature_importance(
            model, feature_names, "test_model",
            save_path=tmp_path / "test_fi.png",
        )

        assert isinstance(fi_df, pd.DataFrame)
        assert "feature" in fi_df.columns
        assert "importance" in fi_df.columns
        assert len(fi_df) == 5

    def test_sorted_descending(self, tmp_path):
        """Feature importances should be sorted descending."""
        from sklearn.ensemble import RandomForestClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)

        fi_df = plot_feature_importance(
            model, [f"f{i}" for i in range(5)], "test",
            save_path=tmp_path / "fi.png",
        )

        importances = fi_df["importance"].values
        assert all(importances[i] >= importances[i+1] for i in range(len(importances)-1))
