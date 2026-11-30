import joblib
import numpy as np
import pytest

from src import config
from src.evaluate import cv_evaluate
from src.features import RARE_CODE, RareCategoryGrouper, RatioFeatures
from src.pipeline import HAS_IMBLEARN, build_pipeline, selected_feature_names


def test_schema_has_36_features():
    assert len(config.ALL_FEATURES) == 36
    assert len(set(config.ALL_FEATURES)) == 36


@pytest.mark.parametrize("stage", list(config.STAGES))
@pytest.mark.parametrize("selector", ["none", "mi", "l1", "rfecv"])
def test_pipeline_fits_and_predicts(fake_xy, stage, selector):
    X, y = fake_xy
    pipe = build_pipeline(stage=stage, selector=selector, k=10)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert len(selected_feature_names(pipe)) > 0


def test_stage_ignores_later_columns(fake_xy):
    """An enrollment-stage pipeline must not use semester features."""
    X, y = fake_xy
    pipe = build_pipeline(stage="enrollment").fit(X, y)
    names = selected_feature_names(pipe)
    assert not any("Curricular" in n or n.startswith(("s1_", "s2_")) for n in names)


def test_ratio_features_safe_division(fake_xy):
    X, _ = fake_xy
    out = RatioFeatures().fit(X).transform(X)
    for col in RatioFeatures.new_columns("sem2"):
        assert out[col].notna().all()
        assert out[col].between(0, 1).all()


def test_rare_grouper_handles_unseen_codes(fake_xy):
    X, _ = fake_xy
    grouper = RareCategoryGrouper(config.NOMINAL, min_freq=0.01).fit(X)
    X_new = X.head(5).copy()
    X_new["Course"] = 12345  # never seen in training
    assert (grouper.transform(X_new)["Course"] == RARE_CODE).all()


def test_ablation_switches(fake_xy):
    X, y = fake_xy
    pipe = build_pipeline(stage="sem1", add_ratios=False, group_rare=False)
    pipe.fit(X, y)
    assert not any(n.startswith("s1_") for n in selected_feature_names(pipe))


def test_cv_evaluate_returns_metrics(fake_xy):
    X, y = fake_xy
    res = cv_evaluate(build_pipeline(stage="sem1"), X, y, label="baseline", n_jobs=1)
    assert 0 <= res["f1_macro_mean"] <= 1
    assert "f1_Enrolled_mean" in res


def test_pipeline_pickles(fake_xy, tmp_path):
    """The Streamlit app loads the pipeline with joblib, so it must round-trip."""
    X, y = fake_xy
    pipe = build_pipeline(stage="sem1", selector="mi", k=10).fit(X, y)
    joblib.dump(pipe, tmp_path / "p.joblib")
    loaded = joblib.load(tmp_path / "p.joblib")
    assert (loaded.predict(X) == pipe.predict(X)).all()


@pytest.mark.skipif(not HAS_IMBLEARN, reason="imbalanced-learn not installed")
def test_smotenc_pipeline(fake_xy):
    X, y = fake_xy
    pipe = build_pipeline(stage="sem1", sampler="smotenc").fit(X, y)
    assert pipe.predict(X).shape == (len(X),)


def test_drop_cols_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown columns"):
        build_pipeline(stage="sem1", drop_cols=["Internationl"])


def test_drop_cols_removes_column_at_every_stage(fake_xy):
    X, y = fake_xy
    for stage in config.STAGES:
        pipe = build_pipeline(stage=stage, drop_cols=["International"]).fit(X, y)
        assert not any("International" in n for n in selected_feature_names(pipe))


def test_rfecv_defaults_and_overrides():
    from src.pipeline import build_selector

    default = build_selector("rfecv")
    assert (default.step, default.n_jobs) == (1, -1)
    fast = build_selector("rfecv", rfecv_step=5, rfecv_n_jobs=1)
    assert (fast.step, fast.n_jobs) == (5, 1)
