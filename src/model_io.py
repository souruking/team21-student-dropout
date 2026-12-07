import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import joblib

from src import config

MODEL_FILE = "best_pipeline.joblib"
CARD_FILE = "model_card.json"
_PACKAGES = (
    "scikit-learn",
    "imbalanced-learn",
    "xgboost",
    "shap",
    "numpy",
    "pandas",
    "joblib",
)


def library_versions() -> dict:
    return {"python": platform.python_version(), **{p: version(p) for p in _PACKAGES}}


def make_card(result: dict, cv_summary: dict, test_metrics: dict, n_train: int) -> dict:

    from src.pipeline import selected_feature_names

    pipe = result["pipe"]
    spec = config.FINAL_MODEL
    params = {k.removeprefix("model__"): v for k, v in result["params"].items()}
    return {
        "model": "XGBoost",
        "stage": spec["stage"],
        "balancing": "balanced class weights (sample_weight); no SMOTE-NC",
        "feature_setup": spec["fe"],
        "best_params": params,
        "input_columns": list(pipe.named_steps["select"].columns),
        "n_model_features": len(selected_feature_names(pipe)),
        "n_train": int(n_train),
        "cv_f1_macro_mean": cv_summary["f1_macro_mean"],
        "cv_f1_macro_std": cv_summary["f1_macro_std"],
        "cv_f1_Enrolled_mean": cv_summary["f1_Enrolled_mean"],
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "model"},
        "classes": config.CLASS_NAMES,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "versions": library_versions(),
    }


def save_model(pipe, card: dict, models_dir: Path = config.MODELS_DIR) -> Path:
    if getattr(pipe, "memory", None) is not None:
        raise ValueError("set memory=None before saving (local cache path)")
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / MODEL_FILE
    joblib.dump(pipe, path)
    (models_dir / CARD_FILE).write_text(json.dumps(card, indent=2, default=str))
    return path


def load_model(models_dir: Path = config.MODELS_DIR):
    models_dir = Path(models_dir)
    pipe = joblib.load(models_dir / MODEL_FILE)
    card = json.loads((models_dir / CARD_FILE).read_text())
    return pipe, card
