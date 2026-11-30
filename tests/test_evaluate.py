import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import label_binarize

from src import config
from src.evaluate import (
    all_scorers,
    comparison_table,
    cv_report,
    get_cv,
    holdout_report,
    plot_confusion,
    timed_fit,
    tuning_summary,
)
from src.pipeline import build_pipeline

BRIEF_METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc_ovr",
    "pr_auc_macro",
]


@pytest.fixture(scope="module")
def split(fake_xy):
    X, y = fake_xy
    return X.iloc[:220], X.iloc[220:], y.iloc[:220], y.iloc[220:]


@pytest.fixture(scope="module")
def fitted(split):
    X_tr, _, y_tr, _ = split
    return build_pipeline(stage="sem1").fit(X_tr, y_tr)


def test_scorers_cover_every_metric_the_brief_requires():
    keys = set(all_scorers())
    assert set(BRIEF_METRICS) <= keys
    for name in config.CLASS_NAMES:
        assert {
            f"precision_{name}",
            f"recall_{name}",
            f"f1_{name}",
            f"pr_auc_{name}",
        } <= keys


def test_holdout_report_matches_sklearn(split, fitted):
    _, X_te, _, y_te = split
    rep = holdout_report(fitted, X_te, y_te, label="lr")
    pred, proba = fitted.predict(X_te), fitted.predict_proba(X_te)
    y_bin = label_binarize(y_te, classes=[0, 1, 2])
    assert rep["accuracy"] == pytest.approx(accuracy_score(y_te, pred), abs=1e-4)
    assert rep["f1_macro"] == pytest.approx(
        f1_score(y_te, pred, average="macro"), abs=1e-4
    )
    assert rep["roc_auc_ovr"] == pytest.approx(
        roc_auc_score(y_te, proba, multi_class="ovr"), abs=1e-4
    )
    ap = [average_precision_score(y_bin[:, i], proba[:, i]) for i in range(3)]
    assert rep["pr_auc_macro"] == pytest.approx(np.mean(ap), abs=1e-4)
    assert rep["pr_auc_Enrolled"] == pytest.approx(ap[1], abs=1e-4)
    assert rep["recall_Dropout"] == pytest.approx(
        recall_score(y_te, pred, labels=[0], average="macro"), abs=1e-4
    )


def test_cv_report_has_mean_and_std_for_every_metric(split):
    X_tr, _, y_tr, _ = split
    rep = cv_report(build_pipeline(stage="sem1"), X_tr, y_tr, label="lr", n_jobs=1)
    for key in all_scorers():
        assert 0 <= rep[f"{key}_mean"] <= 1
        assert rep[f"{key}_std"] >= 0


def test_comparison_table_puts_cv_next_to_test(split, fitted):
    X_tr, X_te, y_tr, y_te = split
    cv_rows = [
        cv_report(build_pipeline(stage="sem1"), X_tr, y_tr, label="lr", n_jobs=1)
    ]
    test_rows = [holdout_report(fitted, X_te, y_te, label="lr")]
    table = comparison_table(cv_rows, test_rows)
    assert list(table.index) == ["lr"]
    assert ("f1_macro", "CV mean") in table.columns and (
        "f1_macro",
        "Test",
    ) in table.columns
    assert table.shape[1] == 3 * len(all_scorers())
    with pytest.raises(ValueError, match="both CV and test"):
        comparison_table(cv_rows, [{**test_rows[0], "model": "other"}])


def test_tuning_summary_reports_the_four_required_items(split):
    X_tr, _, y_tr, _ = split
    pipe = build_pipeline(stage="sem1")
    pre = cv_report(pipe, X_tr, y_tr, label="lr", n_jobs=1)
    search = RandomizedSearchCV(
        pipe,
        {"model__C": [0.1, 1.0, 10.0]},
        n_iter=3,
        scoring="f1_macro",
        cv=get_cv(),
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    search, seconds = timed_fit(search, X_tr, y_tr)
    row = tuning_summary("lr", pre, search, seconds)
    assert row["best_params"].keys() == {"C"}
    assert row["pre_tuning_cv_f1_macro"] == pre["f1_macro_mean"]
    assert row["post_tuning_cv_f1_macro"] == pytest.approx(search.best_score_, abs=1e-4)
    assert row["tuning_time_s"] >= 0 and row["n_candidates"] == 3


def test_plot_confusion_is_a_seaborn_heatmap_with_recall_on_diagonal():
    y_true = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 2, 0, 2])
    ax = plot_confusion(y_true, y_pred, title="t")
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == 9
    assert texts[0].startswith("0.50") and texts[8].startswith("0.75")
    assert [t.get_text() for t in ax.get_xticklabels()] == config.CLASS_NAMES
    plt.close("all")
