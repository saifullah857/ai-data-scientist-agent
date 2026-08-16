"""
Automated, deterministic EDA chart generation.

Charts are rendered with matplotlib/seaborn and saved as PNG files under
outputs/<session_id>/charts/. The Streamlit dashboard reads them directly
from disk. Chart *selection* is bounded (max_numeric, max_categorical) so
we never generate hundreds of useless plots on wide datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering, no display server required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="darkgrid")

MAX_NUMERIC_COLUMNS = 8
MAX_CATEGORICAL_COLUMNS = 8
MAX_CATEGORY_LEVELS_TO_PLOT = 15


def _save(fig: plt.Figure, out_dir: Path, name: str) -> str:
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    return path.name


def perform_eda(
    df: pd.DataFrame,
    output_dir: Path,
    target_column: str | None = None,
) -> dict[str, Any]:
    """
    Generate a bounded set of EDA charts and return metadata describing
    what was produced (used by both the API response and the Streamlit
    dashboard).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    charts: list[dict[str, str]] = []

    # --- Numeric distributions: histogram + boxplot, capped ---
    for col in numeric_cols[:MAX_NUMERIC_COLUMNS]:
        series = df[col].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.histplot(series, kde=True, ax=ax, color="#4f8cff")
        ax.set_title(f"Distribution of {col}")
        fname = _save(fig, output_dir, f"hist_{col}")
        charts.append({"type": "histogram", "column": col, "file": fname})

        fig, ax = plt.subplots(figsize=(5, 2.4))
        sns.boxplot(x=series, ax=ax, color="#4f8cff")
        ax.set_title(f"Box plot of {col}")
        fname = _save(fig, output_dir, f"box_{col}")
        charts.append({"type": "boxplot", "column": col, "file": fname})

    # --- Categorical frequency plots, capped ---
    for col in categorical_cols[:MAX_CATEGORICAL_COLUMNS]:
        counts = df[col].value_counts(dropna=True).head(MAX_CATEGORY_LEVELS_TO_PLOT)
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, color="#3ecf8e")
        ax.set_title(f"Frequency of {col}")
        ax.set_xlabel("count")
        fname = _save(fig, output_dir, f"freq_{col}")
        charts.append({"type": "frequency", "column": col, "file": fname})

    # --- Correlation matrix (numeric columns only) ---
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(min(1.1 * len(numeric_cols) + 2, 10), min(1.1 * len(numeric_cols) + 2, 10)))
        sns.heatmap(corr, annot=len(numeric_cols) <= 12, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation matrix")
        fname = _save(fig, output_dir, "correlation_matrix")
        charts.append({"type": "correlation_matrix", "column": None, "file": fname})

    # --- Target relationship, if target given ---
    if target_column and target_column in df.columns:
        if target_column in numeric_cols:
            for col in [c for c in numeric_cols if c != target_column][:MAX_NUMERIC_COLUMNS]:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                sns.scatterplot(x=df[col], y=df[target_column], ax=ax, color="#f0576b", alpha=0.6)
                ax.set_title(f"{col} vs {target_column}")
                fname = _save(fig, output_dir, f"target_rel_{col}")
                charts.append({"type": "target_relationship", "column": col, "file": fname})
        else:
            for col in numeric_cols[:MAX_NUMERIC_COLUMNS]:
                fig, ax = plt.subplots(figsize=(5, 3.2))
                sns.boxplot(x=df[target_column], y=df[col], ax=ax, color="#4f8cff")
                ax.set_title(f"{col} by {target_column}")
                ax.tick_params(axis="x", rotation=30)
                fname = _save(fig, output_dir, f"target_rel_{col}")
                charts.append({"type": "target_relationship", "column": col, "file": fname})

    return {
        "n_charts": len(charts),
        "charts": charts,
        "numeric_columns_plotted": numeric_cols[:MAX_NUMERIC_COLUMNS],
        "categorical_columns_plotted": categorical_cols[:MAX_CATEGORICAL_COLUMNS],
    }
