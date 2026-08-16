from backend.tools.evaluation import compare_models, evaluate_models, select_best_model
from backend.tools.preprocessing import CLASSIFICATION, preprocess_data
from backend.tools.training import select_candidate_models, train_models


def test_full_classification_pipeline_produces_ranked_models(classification_df):
    prep = preprocess_data(classification_df, "churn", CLASSIFICATION)
    candidates = select_candidate_models(CLASSIFICATION, prep["n_train"], prep["X_train"].shape[1])
    trained = train_models(candidates, prep["X_train"], prep["y_train"])

    assert len(trained["trained_models"]) > 0
    assert trained["failures"] == {}

    evald = evaluate_models(trained["trained_models"], prep["X_test"], prep["y_test"], CLASSIFICATION)
    table = compare_models(evald, CLASSIFICATION)
    best = select_best_model(table)

    assert best is not None
    assert table == sorted(table, key=lambda r: r["f1"], reverse=True)
    for row in table:
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["f1"] <= 1.0


def test_a_broken_model_does_not_crash_the_pipeline(classification_df):
    prep = preprocess_data(classification_df, "churn", CLASSIFICATION)
    candidates = select_candidate_models(CLASSIFICATION, prep["n_train"], prep["X_train"].shape[1])

    class AlwaysFails:
        def fit(self, X, y):
            raise RuntimeError("boom")

    candidates["Broken"] = AlwaysFails()
    trained = train_models(candidates, prep["X_train"], prep["y_train"])

    assert "Broken" in trained["failures"]
    assert len(trained["trained_models"]) >= 1
