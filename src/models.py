from itertools import product

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src import config
from src.pipeline import default_model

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
