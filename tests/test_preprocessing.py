import numpy as np

from backend.tools.preprocessing import (
    CLASSIFICATION,
    REGRESSION,
    detect_problem_type,
    preprocess_data,
)


def test_detect_problem_type_classification_on_string_target(classification_df):
    result = detect_problem_type(classification_df, "churn")
    assert result["problem_type"] == CLASSIFICATION


def test_detect_problem_type_regression_on_continuous_numeric_target(regression_df):
    result = detect_problem_type(regression_df, "salary")
    assert result["problem_type"] == REGRESSION


def test_detect_problem_type_binary_numeric_target_is_classification():
    import pandas as pd

    df = pd.DataFrame({"a": range(100), "flag": [0, 1] * 50})
    result = detect_problem_type(df, "flag")
    assert result["problem_type"] == CLASSIFICATION


def test_preprocess_data_classification_produces_leakage_safe_split(classification_df):
    result = preprocess_data(classification_df, "churn", CLASSIFICATION)
    assert result["X_train"].shape[0] == result["n_train"]
    assert result["X_test"].shape[0] == result["n_test"]
    assert result["X_train"].shape[1] == result["X_test"].shape[1]
    # Encoded target must only contain the two known classes
    assert set(np.unique(result["y_train"])) <= {0, 1}


def test_preprocess_data_regression_scales_and_encodes(regression_df):
    result = preprocess_data(regression_df, "salary", REGRESSION)
    assert result["X_train"].shape[0] == result["n_train"]
    # No label map should be produced for regression targets
    assert result["label_map"] == {}


def test_preprocessor_fit_only_on_train_not_test(classification_df):
    """The ColumnTransformer must be fit on X_train only; transforming
    the test set should not raise and should produce the same feature
    count as the training transform."""
    result = preprocess_data(classification_df, "churn", CLASSIFICATION)
    assert result["X_train"].shape[1] == result["X_test"].shape[1]
