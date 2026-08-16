"""
Deterministic problem-type detection.

Never asks the LLM to decide this — uses dtype + cardinality heuristics,
with the user always able to override via the UI/API.
"""

from __future__ import annotations

import pandas as pd

CLASSIFICATION = "classification"
REGRESSION = "regression"

MAX_CLASSES_FOR_NUMERIC_CLASSIFICATION = 20
MIN_UNIQUE_RATIO_FOR_REGRESSION = 0.05


def detect_problem_type(y: pd.Series) -> dict[str, str | int | float]:
    """Return the detected problem type plus the reasoning behind it."""
    n = len(y)
    n_unique = y.nunique(dropna=True)
    is_numeric = pd.api.types.is_numeric_dtype(y)
    is_float = pd.api.types.is_float_dtype(y)

    if not is_numeric:
        return {
            "problem_type": CLASSIFICATION,
            "reason": f"Target is non-numeric ({y.dtype}); treated as class labels.",
            "n_classes": int(n_unique),
        }

    if is_float and n_unique > MAX_CLASSES_FOR_NUMERIC_CLASSIFICATION:
        return {
            "problem_type": REGRESSION,
            "reason": "Target is a continuous float with many unique values.",
            "n_classes": int(n_unique),
        }

    unique_ratio = n_unique / n if n else 0

    if n_unique <= MAX_CLASSES_FOR_NUMERIC_CLASSIFICATION and unique_ratio < MIN_UNIQUE_RATIO_FOR_REGRESSION * 4:
        return {
            "problem_type": CLASSIFICATION,
            "reason": (
                f"Target is numeric but only has {n_unique} distinct values "
                f"(<= {MAX_CLASSES_FOR_NUMERIC_CLASSIFICATION}), consistent with discrete class labels."
            ),
            "n_classes": int(n_unique),
        }

    return {
        "problem_type": REGRESSION,
        "reason": f"Target is numeric with {n_unique} distinct values, consistent with a continuous target.",
        "n_classes": int(n_unique),
    }
