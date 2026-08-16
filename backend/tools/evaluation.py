"""
Model evaluation, comparison, and best-model selection.

All metrics come from scikit-learn — the LLM only explains numbers it is
handed, never computes them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from backend.tools.preprocessing import CLASSIFICATION, REGRESSION


def _classification_metrics(y_test: np.ndarray, y_pred: np.ndarray, model, X_test) -> dict[str, Any]:
    n_classes = len(np.unique(y_test))
    average = "binary" if n_classes == 2 else "macro"

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average=average, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average=average, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, average=average, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            if n_classes == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba[:, 1])), 4)
            else:
                metrics["roc_auc"] = round(
                    float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro")), 4
                )
        except Exception:  # noqa: BLE001
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    return metrics


def _regression_metrics(y_test: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mse = float(mean_squared_error(y_test, y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }


def evaluate_models(
    trained_models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    problem_type: str,
) -> dict[str, Any]:
    """Evaluate every successfully trained model on the held-out test set."""
    results: dict[str, Any] = {}

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        if problem_type == CLASSIFICATION:
            results[name] = _classification_metrics(y_test, y_pred, model, X_test)
        elif problem_type == REGRESSION:
            results[name] = _regression_metrics(y_test, y_pred)
        else:
            raise ValueError(f"Unknown problem_type: {problem_type}")

    return results


def compare_models(evaluation_results: dict[str, dict[str, Any]], problem_type: str) -> list[dict[str, Any]]:
    """
    Produce a sorted comparison table (best model first).

    Classification is ranked by F1 (robust to class imbalance, unlike
    raw accuracy). Regression is ranked by R^2.
    """
    primary_metric = "f1" if problem_type == CLASSIFICATION else "r2"

    rows = []
    for name, metrics in evaluation_results.items():
        row = {"model": name, **metrics}
        rows.append(row)

    rows.sort(key=lambda r: r.get(primary_metric) or float("-inf"), reverse=True)
    return rows


def select_best_model(
    comparison_table: list[dict[str, Any]],
) -> str | None:
    """The comparison table is already sorted best-first."""
    if not comparison_table:
        return None
    return comparison_table[0]["model"]


def get_feature_importance(model: Any, feature_names: list[str], top_n: int = 15) -> list[dict[str, Any]]:
    """
    Extract feature importance where the model type supports it
    (tree-based models). Returns an empty list otherwise rather than
    fabricating values.
    """
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)

    if importances is None:
        return []

    pairs = list(zip(feature_names, importances))
    pairs.sort(key=lambda p: p[1], reverse=True)
    return [
        {"feature": name, "importance": round(float(val), 5)}
        for name, val in pairs[:top_n]
    ]


def generate_predictions(model: Any, X: np.ndarray) -> dict[str, Any]:
    """Run predictions (and probabilities if available) for arbitrary X."""
    predictions = model.predict(X)
    result: dict[str, Any] = {"predictions": predictions.tolist()}
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            result["probabilities"] = proba.tolist()
        except Exception:  # noqa: BLE001
            pass
    return result
