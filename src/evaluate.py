import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    get_scorer,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)

from src import config

LABELS = list(range(len(config.CLASS_NAMES)))


# Week 2
def get_cv() -> StratifiedKFold:
    """Explicit 5-fold stratified CV with shuffling (brief: do not rely on cv=5)."""
    return StratifiedKFold(
        n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
    )


def get_repeated_cv(n_repeats: int = 5) -> RepeatedStratifiedKFold:
    """5-fold stratified CV repeated n_repeats times."""
    return RepeatedStratifiedKFold(
        n_splits=config.N_SPLITS, n_repeats=n_repeats, random_state=config.RANDOM_STATE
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


# Week 3
def _class_average_precision(y_true, y_proba, cls: int) -> float:
    """PR-AUC (average precision) of one class vs the rest."""
    return average_precision_score(
        np.asarray(y_true) == cls, np.asarray(y_proba)[:, cls]
    )


def all_scorers() -> dict:
    scorers = {
        "accuracy": "accuracy",
        "balanced_acc": "balanced_accuracy",
        "precision_macro": make_scorer(
            precision_score, average="macro", zero_division=0
        ),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
        "pr_auc_macro": make_scorer(
            average_precision_score, response_method="predict_proba", average="macro"
        ),
    }
    for i, name in enumerate(config.CLASS_NAMES):
        scorers[f"precision_{name}"] = make_scorer(
            precision_score, labels=[i], average="macro", zero_division=0
        )
        scorers[f"recall_{name}"] = make_scorer(
            recall_score, labels=[i], average="macro", zero_division=0
        )
        scorers[f"f1_{name}"] = make_scorer(f1_score, labels=[i], average="macro")
        scorers[f"pr_auc_{name}"] = make_scorer(
            _class_average_precision, response_method="predict_proba", cls=i
        )
    return scorers


def cv_report(pipe, X, y, label: str = "", n_jobs: int = -1) -> dict:
    scorers = all_scorers()
    res = cross_validate(
        pipe, X, y, cv=get_cv(), scoring=scorers, n_jobs=n_jobs, error_score="raise"
    )
    out = {"model": label}
    for key in scorers:
        scores = res[f"test_{key}"]
        out[f"{key}_mean"] = round(float(scores.mean()), 4)
        out[f"{key}_std"] = round(float(scores.std()), 4)
    out["fit_time_s"] = round(float(res["fit_time"].mean()), 2)
    return out


def cv_folds(
    pipe, X, y, cv=None, n_jobs: int = -1, params: dict | None = None
) -> pd.DataFrame:
    """Score of every fold for every metric (rows = folds, columns = metrics)."""
    scorers = all_scorers()
    res = cross_validate(
        pipe,
        X,
        y,
        cv=cv or get_cv(),
        scoring=scorers,
        n_jobs=n_jobs,
        error_score="raise",
        params=params,
    )
    return pd.DataFrame({key: res[f"test_{key}"] for key in scorers})


def summarise_folds(folds: pd.DataFrame, label: str = "") -> dict:
    """cv_folds output -> the same {metric}_mean / {metric}_std row as cv_report."""
    out = {"model": label}
    for key in folds.columns:
        out[f"{key}_mean"] = round(float(folds[key].mean()), 4)
        out[f"{key}_std"] = round(float(folds[key].std(ddof=0)), 4)
    return out


def holdout_report(fitted_pipe, X_test, y_test, label: str = "") -> dict:
    """All metrics on the test set. Call once per final model, at the end; never for tuning."""
    out = {"model": label}
    for key, scorer in all_scorers().items():
        scorer = get_scorer(scorer) if isinstance(scorer, str) else scorer
        out[key] = round(float(scorer(fitted_pipe, X_test, y_test)), 4)
    return out


def comparison_table(
    cv_rows: list, test_rows: list, metrics: list | None = None
) -> pd.DataFrame:
    metrics = metrics or list(all_scorers())
    cv = pd.DataFrame(cv_rows).set_index("model")
    test = pd.DataFrame(test_rows).set_index("model")
    missing = set(cv.index) ^ set(test.index)
    if missing:
        raise ValueError(
            f"Models must appear in both CV and test rows: {sorted(missing)}"
        )
    parts = {}
    for m in metrics:
        parts[(m, "CV mean")] = cv[f"{m}_mean"]
        parts[(m, "CV std")] = cv[f"{m}_std"]
        parts[(m, "Test")] = test.loc[cv.index, m]
    table = pd.DataFrame(parts)
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["metric", ""])
    return table


def timed_fit(estimator, X, y, **fit_params):
    start = time.perf_counter()
    estimator.fit(X, y, **fit_params)
    return estimator, round(time.perf_counter() - start, 1)


def tuning_summary(
    name: str, pre_tuning: dict, search, seconds: float, metric: str = "f1_macro"
) -> dict:
    idx = search.best_index_
    results = search.cv_results_
    post_key = (
        f"mean_test_{metric}" if f"mean_test_{metric}" in results else "mean_test_score"
    )
    std_key = post_key.replace("mean_", "std_")
    params = {
        k.removeprefix("model__").removeprefix("estimator__"): v
        for k, v in search.best_params_.items()
    }
    return {
        "model": name,
        f"pre_tuning_cv_{metric}": pre_tuning[f"{metric}_mean"],
        f"post_tuning_cv_{metric}": round(float(results[post_key][idx]), 4),
        "post_tuning_std": round(float(results[std_key][idx]), 4),
        "gain": round(float(results[post_key][idx]) - pre_tuning[f"{metric}_mean"], 4),
        "n_candidates": len(results["params"]),
        "tuning_time_s": seconds,
        "best_params": params,
    }


# plots
def plot_confusion(
    y_true, y_pred, title: str = "", normalize: str | None = "true", ax=None
):
    counts = confusion_matrix(y_true, y_pred, labels=LABELS)
    ax = ax or plt.subplots(figsize=(5.5, 4.5))[1]
    if normalize == "true":
        values = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array(
            [
                [f"{v:.2f}\n({c})" for v, c in zip(vr, cr)]
                for vr, cr in zip(values, counts)
            ]
        )
        fmt, vmax = "", 1.0
    elif normalize is None:
        values, annot, fmt, vmax = counts, True, "d", None
    else:
        raise ValueError("normalize must be 'true' or None")
    sns.heatmap(
        values,
        annot=annot,
        fmt=fmt,
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        cbar=True,
        square=True,
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    return ax


def save_fig(fig, name: str):
    """Save to reports/figures/<name>.png at report quality."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
