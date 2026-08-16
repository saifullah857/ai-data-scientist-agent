from backend.tools.evaluation import compare_models, get_feature_importance, select_best_model
from backend.tools.preprocessing import CLASSIFICATION, preprocess_data
from backend.tools.training import select_candidate_models, train_models


def test_select_best_model_returns_none_on_empty_table():
    assert select_best_model([]) is None


def test_compare_models_ranks_by_correct_primary_metric():
    fake_results = {
        "A": {"accuracy": 0.9, "precision": 0.9, "recall": 0.5, "f1": 0.5},
        "B": {"accuracy": 0.7, "precision": 0.8, "recall": 0.9, "f1": 0.85},
    }
    table = compare_models(fake_results, CLASSIFICATION)
    # B has a higher F1 despite lower accuracy -- must be ranked first
    assert table[0]["model"] == "B"


def test_feature_importance_available_for_tree_models(classification_df):
    prep = preprocess_data(classification_df, "churn", CLASSIFICATION)
    candidates = {"Random Forest": select_candidate_models(CLASSIFICATION, prep["n_train"], 1)["Random Forest"]}
    trained = train_models(candidates, prep["X_train"], prep["y_train"])
    model = trained["trained_models"]["Random Forest"]

    fi = get_feature_importance(model, prep["feature_names"])
    assert len(fi) > 0
    assert all("feature" in row and "importance" in row for row in fi)
