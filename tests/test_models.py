import numpy as np
import pytest

from src import config
from src.models import MODEL_NAMES, PARAM_GRIDS, grid_size, make_model
from src.pipeline import build_pipeline

FAST_FE = {**config.FINAL_FE, "selector": "none"}


def test_grid_sizes_match_the_proposal():
    assert grid_size("random_forest") == 64
    assert grid_size("svm_rbf") == 60
    assert grid_size("xgboost") == 81


def test_final_fe_drop_cols_exist():
    assert set(config.FINAL_FE["drop_cols"]) <= set(config.ALL_FEATURES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_in_the_final_pipeline(fake_xy, name):
    X, y = fake_xy
    pipe = build_pipeline(stage=config.MODEL_STAGE, model=make_model(name), **FAST_FE)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 3) and np.allclose(proba.sum(axis=1), 1)


@pytest.mark.parametrize("name", list(PARAM_GRIDS))
def test_grid_params_are_valid_for_the_pipeline(name):
    pipe = build_pipeline(stage=config.MODEL_STAGE, model=make_model(name), **FAST_FE)
    valid = pipe.get_params()
    for key, values in PARAM_GRIDS[name].items():
        assert key in valid, key
        pipe.set_params(**{key: values[0]})


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="unknown model"):
        make_model("knn")
