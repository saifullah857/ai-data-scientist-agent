"""
Deterministic dataset inspection and profiling tools.

These are plain, testable Python functions with no LLM involvement.
They are later exposed to the Agno agent as callable tools (see
backend/agents/data_scientist_agent.py) so the agent can invoke them
directly instead of "pretending" to analyze data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Cheap, immediate structural facts about the dataset."""
    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }


def _is_high_cardinality(series: pd.Series, threshold_ratio: float = 0.5) -> bool:
    if len(series) == 0:
        return False
    return series.nunique(dropna=True) / len(series) > threshold_ratio


def _split_numeric_categorical(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    # Numeric columns with very few unique values often behave categorically
    # (e.g. 0/1 flags) but we keep the dtype-based split here; downstream
    # preprocessing treats low-cardinality numeric columns appropriately.
    return numeric_cols, categorical_cols


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Full structured profile of the dataset, returned as JSON-safe dict."""
    n_rows = len(df)
    numeric_cols, categorical_cols = _split_numeric_categorical(df)

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / n_rows * 100) if n_rows else missing_counts * 0

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    high_cardinality_cols = [
        c for c in categorical_cols if _is_high_cardinality(df[c])
    ]

    describe_numeric = (
        df[numeric_cols].describe().to_dict() if numeric_cols else {}
    )

    profile = {
        "n_rows": int(n_rows),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in missing_counts.items()},
        "missing_percentage": {c: round(float(v), 2) for c, v in missing_pct.items()},
        "unique_values": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "descriptive_statistics": describe_numeric,
    }
    return profile


def detect_data_quality_issues(df: pd.DataFrame) -> dict[str, Any]:
    """
    Summarize data-quality problems in a structured, agent-consumable form.
    Does not modify the dataframe.
    """
    n_rows = len(df)
    numeric_cols, categorical_cols = _split_numeric_categorical(df)

    issues: list[dict[str, Any]] = []

    missing = df.isna().sum()
    for col, count in missing.items():
        if count > 0:
            pct = round(float(count) / n_rows * 100, 2) if n_rows else 0.0
            issues.append(
                {
                    "type": "missing_values",
                    "column": col,
                    "count": int(count),
                    "percentage": pct,
                    "severity": "high" if pct > 40 else "medium" if pct > 10 else "low",
                }
            )

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        issues.append(
            {
                "type": "duplicate_rows",
                "count": dup_count,
                "percentage": round(dup_count / n_rows * 100, 2) if n_rows else 0.0,
                "severity": "medium" if dup_count / max(n_rows, 1) > 0.05 else "low",
            }
        )

    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:
            issues.append(
                {"type": "constant_column", "column": col, "severity": "low"}
            )

    for col in categorical_cols:
        if _is_high_cardinality(df[col]):
            issues.append(
                {
                    "type": "high_cardinality",
                    "column": col,
                    "unique_values": int(df[col].nunique(dropna=True)),
                    "severity": "medium",
                }
            )

    # Simple IQR-based outlier detection for numeric columns (reporting only —
    # we never silently drop outliers, per project requirements).
    outlier_summary: dict[str, int] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        if len(outliers) > 0:
            outlier_summary[col] = int(len(outliers))
            issues.append(
                {
                    "type": "potential_outliers",
                    "column": col,
                    "count": int(len(outliers)),
                    "severity": "low",
                }
            )

    return {
        "issues": issues,
        "total_issues": len(issues),
        "outlier_summary": outlier_summary,
        "duplicate_rows": dup_count,
    }
