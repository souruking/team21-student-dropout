import numpy as np

from src import config
from src.explain import explain_tree_model, unscaled_features
from src.models import make_model
from src.pipeline import build_pipeline, transform_features

FAST_FE = {**config.FINAL_FE, "selector": "none"}


def _fitted(fake_xy, name="xgboost"):
    X, y = fake_xy
    return build_pipeline(stage="sem1", model=make_model(name), **FAST_FE).fit(X, y), X


def test_unscaled_features_restore_real_units(fake_xy):
    pipe, X = _fitted(fake_xy)
    raw = unscaled_features(pipe, X)
    col = "Admission grade"
    np.testing.assert_allclose(raw[col].to_numpy(), X[col].to_numpy(), atol=1e-8)
    assert list(raw.columns) == list(transform_features(pipe, X).columns)


def test_shap_values_add_up_to_model_output(fake_xy):
    pipe, X = _fitted(fake_xy)
    rows = X.iloc[:10]
    exp = explain_tree_model(pipe, rows)
    assert exp.values.shape[0] == 10 and exp.values.shape[2] == 3
    margin = pipe.named_steps["model"].predict(
        transform_features(pipe, rows).to_numpy(), output_margin=True
    )
    np.testing.assert_allclose(
        exp.values.sum(axis=1) + exp.base_values, margin, atol=1e-4
    )
