import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config

LABELS = list(range(len(config.CLASS_NAMES)))


# CV fold differences


def corrected_resampled_ttest(
    diffs, n_train: int, n_test: int, alpha: float = 0.05
) -> dict:
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    if j < 2:
        raise ValueError("need at least two folds")
    var = (1 / j + n_test / n_train) * d.var(ddof=1)
    se = np.sqrt(var)
    mean = d.mean()
    df = j - 1
    t = mean / se if se > 0 else np.inf * np.sign(mean)
    p = 2 * sps.t.sf(abs(t), df) if np.isfinite(t) else 0.0
    half = sps.t.ppf(1 - alpha / 2, df) * se
    return {
        "mean_diff": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "t": t,
        "p_value": p,
        "n_folds": j,
    }


# test-set bootstrap


def _f1_macro(y, pred, proba):
    return f1_score(y, pred, average="macro")


def _roc_auc(y, pred, proba):
    return roc_auc_score(y, proba, multi_class="ovr", labels=LABELS)


def _pr_auc(y, pred, proba):
    return average_precision_score(np.eye(len(LABELS))[y], proba, average="macro")


def _f1_class(cls):
    return lambda y, pred, proba: f1_score(y, pred, labels=[cls], average="macro")


def _precision_class(cls):
    return lambda y, pred, proba: precision_score(
        y, pred, labels=[cls], average="macro", zero_division=0
    )


def _recall_class(cls):
    return lambda y, pred, proba: recall_score(
        y, pred, labels=[cls], average="macro", zero_division=0
    )


def _pr_auc_class(cls):
    return lambda y, pred, proba: average_precision_score(y == cls, proba[:, cls])


METRICS = {
    "f1_macro": _f1_macro,
    "roc_auc_ovr": _roc_auc,
    "pr_auc_macro": _pr_auc,
    **{f"f1_{name}": _f1_class(i) for i, name in enumerate(config.CLASS_NAMES)},
    **{f"precision_{n}": _precision_class(i) for i, n in enumerate(config.CLASS_NAMES)},
    **{f"recall_{n}": _recall_class(i) for i, n in enumerate(config.CLASS_NAMES)},
    **{f"pr_auc_{n}": _pr_auc_class(i) for i, n in enumerate(config.CLASS_NAMES)},
}


def _stratified_indices(y, n_boot: int, seed: int):
    """n_boot index arrays, each resampling every class with replacement to its own size."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    for _ in range(n_boot):
        yield np.concatenate(
            [rng.choice(idx, size=len(idx), replace=True) for idx in by_class]
        )


def bootstrap_ci(
    y_true,
    pred,
    proba,
    metrics=None,
    n_boot: int = 2000,
    seed: int = config.RANDOM_STATE,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Point estimate and percentile (1 - alpha) CI per metric, stratified bootstrap."""
    y, pred, proba = np.asarray(y_true), np.asarray(pred), np.asarray(proba)
    metrics = metrics or list(METRICS)
    boots = {m: [] for m in metrics}
    for idx in _stratified_indices(y, n_boot, seed):
        for m in metrics:
            boots[m].append(METRICS[m](y[idx], pred[idx], proba[idx]))
    rows = []
    for m in metrics:
        lo, hi = np.percentile(boots[m], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        point = METRICS[m](y, pred, proba)
        rows.append({"metric": m, "estimate": point, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index("metric")


def paired_bootstrap(
    y_true,
    a: tuple,
    b: tuple,
    metrics=None,
    n_boot: int = 2000,
    seed: int = config.RANDOM_STATE,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Difference B - A with a percentile CI; both models scored on the SAME resamples."""
    y = np.asarray(y_true)
    (pa, qa), (pb, qb) = (tuple(map(np.asarray, a)), tuple(map(np.asarray, b)))
    metrics = metrics or list(METRICS)
    diffs = {m: [] for m in metrics}
    for idx in _stratified_indices(y, n_boot, seed):
        for m in metrics:
            score_b = METRICS[m](y[idx], pb[idx], qb[idx])
            diffs[m].append(score_b - METRICS[m](y[idx], pa[idx], qa[idx]))
    rows = []
    for m in metrics:
        d = np.asarray(diffs[m])
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        point = METRICS[m](y, pb, qb) - METRICS[m](y, pa, qa)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append(
            {"metric": m, "diff": point, "ci_low": lo, "ci_high": hi, "p_value": p}
        )
    return pd.DataFrame(rows).set_index("metric")


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the students exactly one of the two models gets right."""
    y = np.asarray(y_true)
    ok_a, ok_b = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    n = only_a + only_b
    p = sps.binomtest(only_b, n, 0.5).pvalue if n else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def paired_bootstrap_class_contrast(
    y_true,
    a: tuple,
    b: tuple,
    cls_x: str,
    cls_y: str,
    n_boot: int = 2000,
    seed: int = config.RANDOM_STATE,
    alpha: float = 0.05,
) -> dict:
    """Is the F1 gain (B - A) of class x different from the F1 gain of class y?"""
    y = np.asarray(y_true)
    (pa, qa), (pb, qb) = (tuple(map(np.asarray, a)), tuple(map(np.asarray, b)))
    fx, fy = METRICS[f"f1_{cls_x}"], METRICS[f"f1_{cls_y}"]

    def contrast(idx):
        gain_x = fx(y[idx], pb[idx], qb[idx]) - fx(y[idx], pa[idx], qa[idx])
        gain_y = fy(y[idx], pb[idx], qb[idx]) - fy(y[idx], pa[idx], qa[idx])
        return gain_x - gain_y

    d = np.array([contrast(idx) for idx in _stratified_indices(y, n_boot, seed)])
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {
        "diff": contrast(np.arange(len(y))),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p,
    }
