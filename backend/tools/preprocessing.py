"""
Deterministic preprocessing: problem-type detection, train/test split,
and a leakage-safe sklearn Pipeline/ColumnTransformer.

No LLM involvement — all decisions here are rule-based and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLASSIFICATION = "classification"
REGRESSION = "regression"

HIGH_CARDINALITY_RATIO = 0.5
MAX_ONEHOT_LEVELS = 20


def detect_problem_type(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """
    Rule-based classification/regression detection.

    Heuristics:
    - Non-numeric target -> classification.
    - Numeric target with few unique values relative to row count
      (<= 20 distinct values AND <5% of rows) -> classification
      (e.g. encoded categories, star ratings, 0/1 flags).
    - Otherwise numeric with many distinct values -> regression.
    """
    series = df[target_column].dropna()
    n_rows = len(series)
    n_unique = series.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(series)

    reason: str
    if not is_numeric:
        problem_type = CLASSIFICATION
        reason = "Target column is non-numeric, so this is a classification task."
    elif n_unique <= 2:
        problem_type = CLASSIFICATION
        reason = "Target has only 2 unique numeric values (binary classification)."
    elif n_unique <= 20 and (n_rows == 0 or n_unique / n_rows < 0.05):
        problem_type = CLASSIFICATION
        reason = (
            f"Target has only {n_unique} unique numeric values relative to "
            f"{n_rows} rows, indicating discrete classes rather than a "
            f"continuous quantity."
        )
    else:
        problem_type = REGRESSION
        reason = (
            f"Target is numeric with {n_unique} unique values, consistent "
            f"with a continuous quantity."
        )

    return {
        "problem_type": problem_type,
        "reason": reason,
        "target_unique_values": int(n_unique),
        "target_dtype": str(series.dtype),
    }


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Consistent train/test split, stratified for classification when possible."""
    working = df.dropna(subset=[target_column]).copy()
    X = working.drop(columns=[target_column])
    y = working[target_column]

    stratify = None
    if problem_type == CLASSIFICATION:
        counts = y.value_counts()
        if (counts >= 2).all() and y.nunique() > 1:
            stratify = y

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


@dataclass
class PreprocessingPlan:
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_features: list[str]
    scale_numeric: bool


def build_preprocessing_plan(X: pd.DataFrame) -> PreprocessingPlan:
    """
    Decide, deterministically, how each feature should be treated:
    - Constant columns are dropped (no signal).
    - Extremely high-cardinality categoricals (e.g. free-text/IDs) are
      dropped to avoid an unusable explosion of one-hot columns.
    - Remaining columns are split into numeric vs. categorical.
    """
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    dropped: list[str] = []

    n_rows = len(X)
    for col in X.columns:
        nunique = X[col].nunique(dropna=True)
        if nunique <= 1:
            dropped.append(col)
            continue

        if pd.api.types.is_numeric_dtype(X[col]):
            numeric_features.append(col)
        else:
            ratio = nunique / n_rows if n_rows else 0
            if ratio > HIGH_CARDINALITY_RATIO or nunique > 200:
                dropped.append(col)
            else:
                categorical_features.append(col)

    return PreprocessingPlan(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_features=dropped,
        scale_numeric=True,
    )


def build_preprocessor(plan: PreprocessingPlan) -> ColumnTransformer:
    """
    Build a leakage-safe ColumnTransformer. It must only ever be `.fit()`
    on training data; `.transform()` is used thereafter for test data and
    live predictions.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=MAX_ONEHOT_LEVELS,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []
    if plan.numeric_features:
        transformers.append(("numeric", numeric_pipeline, plan.numeric_features))
    if plan.categorical_features:
        transformers.append(("categorical", categorical_pipeline, plan.categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def encode_target(y: pd.Series, problem_type: str) -> tuple[np.ndarray, dict[str, Any]]:
    """
    For classification, map labels to integer codes (needed by some
    metrics/models) and keep the mapping so predictions can be decoded
    back to human-readable labels later.
    """
    if problem_type != CLASSIFICATION:
        return y.to_numpy(), {}

    categories = sorted(y.dropna().unique().tolist(), key=lambda v: str(v))
    label_to_code = {label: i for i, label in enumerate(categories)}
    code_to_label = {i: label for label, i in label_to_code.items()}
    encoded = y.map(label_to_code).to_numpy()
    return encoded, {"label_to_code": label_to_code, "code_to_label": code_to_label}


def preprocess_data(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
) -> dict[str, Any]:
    """
    Orchestrates: split -> build plan -> build+fit preprocessor on train
    only -> transform train/test -> encode target if classification.

    Returns everything downstream training/evaluation code needs.
    """
    X_train, X_test, y_train, y_test = split_dataset(df, target_column, problem_type)

    plan = build_preprocessing_plan(X_train)
    preprocessor = build_preprocessor(plan)

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    y_train_enc, label_map = encode_target(y_train, problem_type)
    y_test_enc, _ = encode_target(y_test, problem_type)
    if problem_type == CLASSIFICATION and label_map:
        # Re-map test labels using the *training* label map so unseen test
        # labels don't silently create new codes.
        y_test_enc = y_test.map(label_map["label_to_code"]).to_numpy()

    feature_names = list(preprocessor.get_feature_names_out())

    return {
        "preprocessor": preprocessor,
        "plan": plan,
        "X_train": X_train_t,
        "X_test": X_test_t,
        "y_train": y_train_enc,
        "y_test": y_test_enc,
        "feature_names": feature_names,
        "label_map": label_map,
        "raw_X_train_columns": list(X_train.columns),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
