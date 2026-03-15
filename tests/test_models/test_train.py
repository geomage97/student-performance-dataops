import sys
from pathlib import Path
import pytest
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.train import compute_metrics


def test_compute_metrics_valid():
    """Metrics should be computed correctly."""
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 1, 0, 1, 1])
    y_proba = np.array([0.9, 0.8, 0.2, 0.6, 0.85])

    metrics = compute_metrics(y_true, y_pred, y_proba)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "auc_roc" in metrics
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1_score"] <= 1


def test_compute_metrics_without_proba():
    """Metrics should work without probability scores."""
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0])

    metrics = compute_metrics(y_true, y_pred)
    assert "accuracy" in metrics
    assert "auc_roc" not in metrics


def test_logistic_regression_fits():
    """A simple model should train and predict."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = (X[:, 0] > 0).astype(int)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert hasattr(model, "predict_proba")
