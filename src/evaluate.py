from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import config


def get_cv() -> StratifiedKFold:
    """Explicit 5-fold stratified CV with shuffling (brief: do not rely on cv=5)."""
    return StratifiedKFold(
        n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
    )


def _scorers() -> dict:
    scorers = {"f1_macro": "f1_macro", "balanced_acc": "balanced_accuracy"}
    for i, name in enumerate(config.CLASS_NAMES):
        scorers[f"f1_{name}"] = make_scorer(f1_score, labels=[i], average="macro")
    return scorers


def cv_evaluate(pipe, X, y, label: str = "", n_jobs: int = -1) -> dict:
    """5-fold CV -> mean and std of macro-F1, balanced accuracy and per-class F1."""
    res = cross_validate(
        pipe, X, y, cv=get_cv(), scoring=_scorers(), n_jobs=n_jobs, error_score="raise"
    )
    out = {"step": label}
    for key in _scorers():
        scores = res[f"test_{key}"]
        out[f"{key}_mean"] = round(scores.mean(), 4)
        out[f"{key}_std"] = round(scores.std(), 4)
    out["fit_time_s"] = round(res["fit_time"].mean(), 2)
    return out


def log_step(result: dict, notes: str = "", path=None) -> pd.DataFrame:
    """Append one CV result to reports/tables/fe_step_log.csv and return the full log."""
    path = path or config.TABLES_DIR / "fe_step_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                **result,
                "notes": notes,
                "logged_at": datetime.now().isoformat(timespec="seconds"),
            }
        ]
    )
    log = (
        pd.concat([pd.read_csv(path), row], ignore_index=True) if path.exists() else row
    )
    log.to_csv(path, index=False)
    return log


def compare(results: list, baseline_label: str | None = None) -> pd.DataFrame:
    """Results table with the macro-F1 change against the baseline row (first row by default)."""
    df = pd.DataFrame(results).set_index("step")
    base = df.loc[baseline_label] if baseline_label else df.iloc[0]
    df["delta_f1_macro"] = (df["f1_macro_mean"] - base["f1_macro_mean"]).round(4)
    return df


def plot_confusion(
    y_true, y_pred, title: str = "", normalize: str | None = "true", ax=None
):
    """Confusion matrix as a heatmap (brief: never print it as a raw array)."""
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=config.CLASS_NAMES,
        normalize=normalize,
        cmap="Blues",
        ax=ax,
        values_format=".2f" if normalize else "d",
    )
    ax.set_title(title)
    return ax


def save_fig(fig, name: str):
    """Save to reports/figures/<name>.png at report quality."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
