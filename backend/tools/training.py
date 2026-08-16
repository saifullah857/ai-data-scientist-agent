"""
Model selection and training.

Model *choice* is rule-based (dataset size, class balance) — never
delegated to the LLM. A failed model never crashes the whole pipeline;
failures are captured and reported alongside successful models.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.tools.preprocessing import CLASSIFICATION, REGRESSION

RANDOM_STATE = 42


def select_candidate_models(
    problem_type: str,
    n_train_samples: int,
    n_features: int,
) -> dict[str, Any]:
    """
    Choose a sensible subset of models rather than blindly training every
    algorithm in the spec. KNN and SVM are skipped on large datasets
    (expensive/slow); Gradient Boosting is skipped on tiny datasets
    (prone to overfitting with too few samples).
    """
    models: dict[str, Any] = {}

    if problem_type == CLASSIFICATION:
        models["Logistic Regression"] = LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        )
        models["Decision Tree"] = DecisionTreeClassifier(random_state=RANDOM_STATE)
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )

        if n_train_samples <= 5000:
            models["KNN"] = KNeighborsClassifier()
            models["SVM"] = SVC(probability=True, random_state=RANDOM_STATE)

        if n_train_samples >= 30:
            models["Gradient Boosting"] = GradientBoostingClassifier(
                random_state=RANDOM_STATE
            )

    elif problem_type == REGRESSION:
        models["Linear Regression"] = LinearRegression()
        models["Ridge"] = Ridge(random_state=RANDOM_STATE)
        models["Lasso"] = Lasso(random_state=RANDOM_STATE)
        models["Decision Tree Regressor"] = DecisionTreeRegressor(
            random_state=RANDOM_STATE
        )
        models["Random Forest Regressor"] = RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )

        if n_train_samples >= 30:
            models["Gradient Boosting Regressor"] = GradientBoostingRegressor(
                random_state=RANDOM_STATE
            )

    else:
        raise ValueError(f"Unknown problem_type: {problem_type}")

    return models


def train_models(
    candidate_models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """
    Train each candidate model. Failures are isolated per-model and never
    abort the rest of the run.
    """
    trained: dict[str, Any] = {}
    failures: dict[str, str] = {}
    timings: dict[str, float] = {}

    for name, model in candidate_models.items():
        start = time.time()
        try:
            model.fit(X_train, y_train)
            trained[name] = model
            timings[name] = round(time.time() - start, 3)
        except Exception as exc:  # noqa: BLE001 - intentional broad catch
            failures[name] = f"{type(exc).__name__}: {exc}"

    return {"trained_models": trained, "failures": failures, "training_time_seconds": timings}
