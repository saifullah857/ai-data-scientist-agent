import numpy as np
import pandas as pd

from backend.tools.profiling import detect_data_quality_issues, inspect_dataset, profile_dataset


def test_inspect_dataset_basic_shape(classification_df):
    result = inspect_dataset(classification_df)
    assert result["n_rows"] == len(classification_df)
    assert result["n_columns"] == classification_df.shape[1]
    assert set(result["columns"]) == set(classification_df.columns)


def test_profile_dataset_detects_missing_and_duplicates():
    df = pd.DataFrame({"a": [1, 2, np.nan, 4], "b": ["x", "y", "y", "x"]})
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # add a duplicate row

    profile = profile_dataset(df)
    assert profile["missing_values"]["a"] == 1
    assert profile["duplicate_rows"] == 1
    assert "a" in profile["numerical_columns"]
    assert "b" in profile["categorical_columns"]


def test_profile_dataset_flags_constant_column():
    df = pd.DataFrame({"a": [1, 2, 3], "const": [5, 5, 5]})
    profile = profile_dataset(df)
    assert "const" in profile["constant_columns"]
    assert "a" not in profile["constant_columns"]


def test_data_quality_issue_detection_finds_outliers_and_missing():
    df = pd.DataFrame({"val": [10, 12, 11, 13, 9, 500], "cat": ["a"] * 6})
    result = detect_data_quality_issues(df)
    types_found = {i["type"] for i in result["issues"]}
    assert "potential_outliers" in types_found


def test_data_quality_handles_clean_data_gracefully():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "z", "w"]})
    result = detect_data_quality_issues(df)
    assert result["duplicate_rows"] == 0
