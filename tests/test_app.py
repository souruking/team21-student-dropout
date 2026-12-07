"""Smoke test of the Streamlit app (needs models/best_pipeline.joblib and app/form_spec.json)."""

import pytest

from src import config

APP = config.ROOT / "app" / "app.py"
pytestmark = pytest.mark.skipif(
    not (config.MODELS_DIR / "best_pipeline.joblib").exists(), reason="no saved model"
)


def _run(at):
    at.run(timeout=120)
    assert not at.exception, at.exception
    return at


def test_app_runs_with_default_values():
    from streamlit.testing.v1 import AppTest

    at = _run(AppTest.from_file(str(APP)))
    assert any("dropout risk" in m.value for m in at.markdown)
    assert len(at.get("progress")) == len(config.CLASS_NAMES)


def test_every_preset_loads_and_predicts():
    from streamlit.testing.v1 import AppTest

    at = _run(AppTest.from_file(str(APP)))
    presets = [b for b in at.sidebar.button if b.label[:2] in ("A:", "B:", "C:", "D:")]
    assert len(presets) == 4
    for i in range(len(presets)):
        at.sidebar.button[i].click()
        _run(at)
        assert any("Actual outcome" in m.value for m in at.sidebar.info)
