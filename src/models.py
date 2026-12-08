import time
from itertools import product

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src import config
from src.pipeline import build_pipeline, default_model, transform_features

N_ITER = 50
XGB_MAX_TREES = 1000
XGB_EARLY_STOPPING_ROUNDS = 30


def make_model(name: str):
    """Untuned estimator with library defaults (the 'pre-tuning' model)."""
    if name == "logreg":
        return default_model()
    if name == "random_forest":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=1)
    if name == "svm_rbf":
        return CalibratedClassifierCV(
            SVC(kernel="rbf"), method="sigmoid", ensemble=False
        )
    if name == "xgboost":
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=config.RANDOM_STATE,
            n_jobs=1,
        )
    raise ValueError(f"unknown model {name!r}; choose from {list(MODEL_NAMES)}")


PARAM_GRIDS = {
    "random_forest": {
        "model__n_estimators": [200, 400, 600, 800],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt", "log2"],
    },
    "svm_rbf": {
        "model__estimator__C": [0.1, 0.3, 1, 3, 10, 30],
        "model__estimator__gamma": [
            "scale",
            0.0003,
            0.001,
            0.003,
            0.01,
            0.03,
            0.1,
            0.3,
            1,
            3,
        ],
    },
    "xgboost": {
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.1, 0.3],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
    },
}

MODEL_NAMES = ("logreg", "random_forest", "svm_rbf", "xgboost")
DISPLAY_NAMES = {
    "logreg": "Logistic Regression (baseline)",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
    "xgboost": "XGBoost",
}


def grid_size(name: str) -> int:
    """Number of combinations in a model's grid."""
    return len(list(product(*PARAM_GRIDS[name].values())))


def tune_xgboost(
    X,
    y,
    stage: str = config.MODEL_STAGE,
    fe: dict | None = None,
    balanced_weights: bool = False,
    memory=None,
    n_iter: int = N_ITER,
    search_trees: int = 300,
    val_size: float = 0.15,
    n_jobs: int = -1,
) -> dict:
    """Tune an XGBoost pipeline the same way for every stage or balancing variant."""

    from src.evaluate import get_cv

    fe = dict(config.FINAL_FE if fe is None else fe)
    if balanced_weights and fe.get("sampler") != "none":
        raise ValueError(
            "balanced_weights=True is meant for sampler='none' (no double balancing)"
        )

    def make():
        return build_pipeline(
            stage=stage, model=make_model("xgboost"), memory=memory, **fe
        )

    def weights(target):
        if not balanced_weights:
            return {}
        return {"model__sample_weight": compute_sample_weight("balanced", target)}

    start = time.perf_counter()
    search = RandomizedSearchCV(
        make().set_params(model__n_estimators=search_trees),
        param_distributions=PARAM_GRIDS["xgboost"],
        n_iter=n_iter,
        scoring=config.SCORING,
        cv=get_cv(),
        random_state=config.RANDOM_STATE,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X, y, **weights(y))

    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=val_size, stratify=y, random_state=config.RANDOM_STATE
    )
    es = make().set_params(**search.best_params_, model__n_estimators=XGB_MAX_TREES)
    es.fit(X_fit, y_fit, **weights(y_fit))
    X_val_t = transform_features(es, X_val).to_numpy()
    es.set_params(model__early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS)
    es_fit_params = {"model__eval_set": [(X_val_t, y_val)], "model__verbose": False}
    if balanced_weights:
        es_fit_params["model__sample_weight_eval_set"] = [
            compute_sample_weight("balanced", y_val)
        ]
    es.fit(X_fit, y_fit, **weights(y_fit), **es_fit_params)
    n_trees = es.named_steps["model"].best_iteration + 1

    params = {**search.best_params_, "model__n_estimators": n_trees}
    return {
        "pipe": make().set_params(**params),
        "params": params,
        "n_trees": n_trees,
        "search_cv_f1": float(search.best_score_),
        "search_cv_std": float(
            search.cv_results_["std_test_score"][search.best_index_]
        ),
        "seconds": round(time.perf_counter() - start, 1),
        "fit_params": weights(y),
    }


def fit_tuned(result: dict, X, y):
    """Fit a tune_xgboost() result on X, y (with its sample weights) for saving."""
    pipe = clone(result["pipe"]).fit(X, y, **result["fit_params"])
    pipe.set_params(memory=None)
    return pipe


def train_final_model(X, y, memory=None, **tune_kwargs) -> dict:
    """Tune and fit the deployed model (config.FINAL_MODEL) on all of X, y."""
    spec = config.FINAL_MODEL
    result = tune_xgboost(
        X,
        y,
        stage=spec["stage"],
        fe=spec["fe"],
        balanced_weights=spec["balanced_weights"],
        memory=memory,
        **tune_kwargs,
    )
    return {**result, "pipe": fit_tuned(result, X, y)}
