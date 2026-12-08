import numpy as np
import pytest

from src import config, evaluate, model_io
from src.models import train_final_model

FAST = dict(n_iter=2, search_trees=20, n_jobs=1)


@pytest.fixture(scope="module")
def final(fake_xy, tmp_path_factory):
    X, y = fake_xy
    cache = tmp_path_factory.mktemp("cache")
    # RFECV is slow and irrelevant here; everything else follows config.FINAL_MODEL
    orig = config.FINAL_MODEL["fe"]
    config.FINAL_MODEL["fe"] = {**orig, "selector": "none"}
    try:
        result = train_final_model(X, y, memory=str(cache), **FAST)
    finally:
        config.FINAL_MODEL["fe"] = orig
    return X, y, result


def test_final_model_spec_is_class_weighted_without_smote():
    spec = config.FINAL_MODEL
    assert spec["balanced_weights"] and spec["fe"]["sampler"] == "none"
    assert config.FINAL_FE["sampler"] == "smotenc"  # Week 2/3 record unchanged


def test_train_final_model_is_fitted_and_cache_free(final):
    X, y, result = final
    pipe = result["pipe"]
    assert pipe.memory is None
    assert "smote" not in pipe.named_steps
    assert pipe.named_steps["model"].n_estimators == result["n_trees"]
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 3) and np.allclose(proba.sum(axis=1), 1)


def test_save_and_load_round_trip(final, tmp_path):
    X, y, result = final
    folds = evaluate.cv_folds(result["pipe"], X, y, n_jobs=1, params=result["fit_params"])
    card = model_io.make_card(
        result,
        evaluate.summarise_folds(folds),
        evaluate.holdout_report(result["pipe"], X, y),
        n_train=len(X),
    )
    model_io.save_model(result["pipe"], card, tmp_path)
    pipe, loaded = model_io.load_model(tmp_path)
    assert np.allclose(pipe.predict_proba(X), result["pipe"].predict_proba(X))
    assert loaded["input_columns"] == card["input_columns"]
    assert loaded["versions"]["xgboost"] == card["versions"]["xgboost"]


def test_save_refuses_a_pipeline_with_a_cache(final, tmp_path):
    pipe = final[2]["pipe"]
    pipe.set_params(memory="somewhere")
    try:
        with pytest.raises(ValueError, match="memory=None"):
            model_io.save_model(pipe, {}, tmp_path)
    finally:
        pipe.set_params(memory=None)
