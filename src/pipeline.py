from functools import partial

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import (
    RFECV,
    SelectFromModel,
    SelectKBest,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import ColumnSelector, RareCategoryGrouper, RatioFeatures

try:  # imblearn's Pipeline applies samplers during fit only, never at predict time
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline

    HAS_IMBLEARN = True
except ImportError:  # lets the non-SMOTE parts run before imblearn is installed
    Pipeline = SkPipeline
    HAS_IMBLEARN = False

SELECTORS = ("none", "mi", "rfecv", "l1")
SK_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def build_preprocessor(stage: str, add_ratios: bool = True) -> ColumnTransformer:
    cols = config.stage_columns(stage)
    numeric = cols["numeric"] + (RatioFeatures.new_columns(stage) if add_ratios else [])

    nominal_pipe = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_pipe = SkPipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    numeric_pipe = SkPipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("nominal", nominal_pipe, cols["nominal"]),
            ("binary", binary_pipe, cols["binary"]),
            ("numeric", numeric_pipe, numeric),
        ],
        verbose_feature_names_out=False,
    )


def build_selector(method: str = "none", k: int = 30):
    """Feature-selection step. Week 2 compares 'mi' vs 'rfecv' (proposal section 5)."""
    if method == "none":
        return "passthrough"
    if method == "mi":
        score = partial(mutual_info_classif, random_state=config.RANDOM_STATE)
        return SelectKBest(score_func=score, k=k)
    if method == "rfecv":
        return RFECV(
            estimator=LogisticRegression(max_iter=2000),
            step=1,
            min_features_to_select=5,
            scoring=config.SCORING,
            cv=StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE),
            n_jobs=-1,
        )
    if method == "l1":
        l1 = {"l1_ratio": 1.0} if SK_VERSION >= (1, 8) else {"penalty": "l1"}
        return SelectFromModel(
            LogisticRegression(
                solver="saga",
                C=0.5,
                max_iter=5000,
                random_state=config.RANDOM_STATE,
                **l1,
            )
        )
    raise ValueError(f"selector must be one of {SELECTORS}, got {method!r}")


def default_model(class_weight=None):
    """Baseline: multinomial Logistic Regression, default params"""
    return LogisticRegression(max_iter=2000, class_weight=class_weight)


def build_pipeline(
    stage: str = "sem1",
    model=None,
    selector: str = "none",
    k: int = 30,
    sampler: str = "none",  # "none" | "smotenc"
    add_ratios: bool = True,
    group_rare: bool = True,
    rare_min_freq: float = 0.01,
):
    cols = config.stage_columns(stage)
    steps = [("select", ColumnSelector(cols["all"]))]

    steps.append(
        (
            "rare",
            RareCategoryGrouper(cols["nominal"], rare_min_freq)
            if group_rare
            else "passthrough",
        )
    )

    if sampler == "smotenc":
        if not HAS_IMBLEARN:
            raise ImportError(
                "sampler='smotenc' needs imbalanced-learn: pip install imbalanced-learn"
            )
        categorical = (
            cols["nominal"] + cols["binary"]
        )  # keep flags 0/1 in synthetic rows
        cat_idx = [i for i, c in enumerate(cols["all"]) if c in categorical]
        steps.append(
            (
                "smote",
                SMOTENC(categorical_features=cat_idx, random_state=config.RANDOM_STATE),
            )
        )
    elif sampler != "none":
        raise ValueError(f"sampler must be 'none' or 'smotenc', got {sampler!r}")

    steps.append(("ratios", RatioFeatures() if add_ratios else "passthrough"))
    steps.append(("preprocess", build_preprocessor(stage, add_ratios)))
    steps.append(("select_features", build_selector(selector, k)))
    steps.append(("model", model if model is not None else default_model()))
    return Pipeline(steps)


def selected_feature_names(fitted_pipe) -> list:
    """Names of the features the model actually sees (for notebook 02's final note)."""
    names = fitted_pipe.named_steps["preprocess"].get_feature_names_out()
    sel = fitted_pipe.named_steps["select_features"]
    if sel != "passthrough":
        names = names[sel.get_support()]
    return list(names)
