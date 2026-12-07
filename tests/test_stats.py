import numpy as np
import pytest
from scipy import stats as sps
from sklearn.metrics import f1_score

from src import config
from src.evaluate import cv_folds, get_repeated_cv, summarise_folds
from src.models import tune_xgboost
from src.pipeline import build_pipeline
from src.stats import (
    bootstrap_ci,
    corrected_resampled_ttest,
    mcnemar_exact,
    paired_bootstrap,
)

FAST_FE = {**config.FINAL_FE, "selector": "none"}


@pytest.fixture(scope="module")
def preds():
    rng = np.random.default_rng(1)
    y = rng.choice([0, 1, 2], size=300, p=[0.32, 0.18, 0.50])
    good = np.where(rng.random(300) < 0.8, y, rng.integers(0, 3, 300))
    bad = np.where(rng.random(300) < 0.5, y, rng.integers(0, 3, 300))

    def proba(pred):
        p = np.full((len(pred), 3), 0.1)
        p[np.arange(len(pred)), pred] = 0.8
        return p

    return y, (bad, proba(bad)), (good, proba(good))


def test_corrected_ttest_is_wider_than_plain_ttest():
    d = np.array([0.02, 0.03, 0.01, 0.04, 0.02, 0.03, 0.02, 0.01, 0.03, 0.02])
    res = corrected_resampled_ttest(d, n_train=800, n_test=200)
    plain = sps.ttest_1samp(d, 0)
    assert res["mean_diff"] == pytest.approx(d.mean())
    assert res["p_value"] > plain.pvalue
    assert res["ci_low"] < d.mean() < res["ci_high"]


def test_corrected_ttest_matches_formula():
    d = np.array([0.1, 0.2, 0.15, 0.05, 0.12])
    res = corrected_resampled_ttest(d, n_train=4, n_test=1)
    se = np.sqrt((1 / 5 + 1 / 4) * d.var(ddof=1))
    assert res["t"] == pytest.approx(d.mean() / se)


def test_bootstrap_ci_contains_point_estimate(preds):
    y, _, (pred, proba) = preds
    ci = bootstrap_ci(y, pred, proba, metrics=["f1_macro", "pr_auc_macro"], n_boot=300)
    assert ci.loc["f1_macro", "estimate"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert (ci["ci_low"] <= ci["estimate"]).all() and (ci["estimate"] <= ci["ci_high"]).all()


def test_paired_bootstrap_detects_a_clearly_better_model(preds):
    y, a, b = preds
    diff = paired_bootstrap(y, a, b, metrics=["f1_macro"], n_boot=300)
    assert diff.loc["f1_macro", "diff"] > 0.1
    assert diff.loc["f1_macro", "ci_low"] > 0 and diff.loc["f1_macro", "p_value"] < 0.01
    same = paired_bootstrap(y, a, a, metrics=["f1_macro"], n_boot=100)
    assert same.loc["f1_macro", "diff"] == 0 and same.loc["f1_macro", "p_value"] == 1.0


def test_mcnemar_counts_discordant_students():
    y = np.array([0, 0, 1, 1, 2, 2])
    a = np.array([0, 1, 1, 0, 2, 2])  # right on 0, 2, 4, 5
    b = np.array([0, 0, 1, 1, 2, 0])  # right on 0, 1, 2, 3, 4
    res = mcnemar_exact(y, a, b)
    assert (res["only_a_correct"], res["only_b_correct"]) == (1, 2)


def test_cv_folds_are_paired_and_summarised(fake_xy):
    X, y = fake_xy
    cv = get_repeated_cv(n_repeats=2)
    a = cv_folds(build_pipeline(stage="sem1", **FAST_FE), X, y, cv=cv, n_jobs=1)
    b = cv_folds(build_pipeline(stage="sem1", **FAST_FE), X, y, cv=cv, n_jobs=1)
    assert len(a) == 10
    np.testing.assert_allclose(a["f1_macro"], b["f1_macro"])  # same folds -> same scores
    row = summarise_folds(a, "lr")
    assert row["f1_macro_mean"] == pytest.approx(a["f1_macro"].mean(), abs=1e-4)


def test_tune_xgboost_returns_a_fittable_pipeline(fake_xy):
    X, y = fake_xy
    res = tune_xgboost(X, y, stage="sem1", fe=FAST_FE, n_iter=2, search_trees=20, n_jobs=1)
    assert res["n_trees"] >= 1 and res["params"]["model__n_estimators"] == res["n_trees"]
    res["pipe"].fit(X, y, **res["fit_params"])
    assert res["pipe"].predict_proba(X).shape == (len(X), 3)


def test_tune_xgboost_balanced_weights_need_no_sampler(fake_xy):
    X, y = fake_xy
    with pytest.raises(ValueError, match="sampler"):
        tune_xgboost(X, y, fe=FAST_FE, balanced_weights=True, n_iter=1)
    res = tune_xgboost(X, y, fe={**FAST_FE, "sampler": "none"}, balanced_weights=True,
                       n_iter=2, search_trees=20, n_jobs=1)
    assert "model__sample_weight" in res["fit_params"]


def test_class_contrast_is_zero_for_identical_gains(preds):
    from src.stats import paired_bootstrap_class_contrast

    y, bad, good = preds
    same = paired_bootstrap_class_contrast(y, bad, bad, "Enrolled", "Dropout", n_boot=200)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    res = paired_bootstrap_class_contrast(y, bad, good, "Enrolled", "Dropout", n_boot=200)
    assert res["ci_low"] <= res["diff"] <= res["ci_high"] and 0 <= res["p_value"] <= 1


def test_per_class_bootstrap_metrics_match_sklearn(preds):
    from sklearn.metrics import precision_score, recall_score

    y, _, (pred, proba) = preds
    ci = bootstrap_ci(y, pred, proba, metrics=["precision_Enrolled", "recall_Enrolled",
                                                "pr_auc_Enrolled"], n_boot=100)
    assert ci.loc["precision_Enrolled", "estimate"] == pytest.approx(
        precision_score(y, pred, labels=[1], average="macro"))
    assert ci.loc["recall_Enrolled", "estimate"] == pytest.approx(
        recall_score(y, pred, labels=[1], average="macro"))
