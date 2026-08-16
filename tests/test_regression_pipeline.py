from backend.tools.evaluation import compare_models, evaluate_models, select_best_model
from backend.tools.preprocessing import REGRESSION, preprocess_data
from backend.tools.training import select_candidate_models, train_models


def test_full_regression_pipeline_produces_ranked_models(regression_df):
    prep = preprocess_data(regression_df, "salary", REGRESSION)
    candidates = select_candidate_models(REGRESSION, prep["n_train"], prep["X_train"].shape[1])
    trained = train_models(candidates, prep["X_train"], prep["y_train"])

    assert len(trained["trained_models"]) > 0

    evald = evaluate_models(trained["trained_models"], prep["X_test"], prep["y_test"], REGRESSION)
    table = compare_models(evald, REGRESSION)
    best = select_best_model(table)

    assert best is not None
    assert table == sorted(table, key=lambda r: r["r2"], reverse=True)
    # Our synthetic regression data has strong signal; best model should fit reasonably well.
    assert table[0]["r2"] > 0.5
