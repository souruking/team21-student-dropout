import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

RARE_CODE = -1  # integer label for the grouped "Other" category (keeps SMOTE-NC happy)


class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = tuple(columns)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    def __init__(self, columns, min_freq=0.01):
        self.columns = columns
        self.min_freq = min_freq

    def fit(self, X, y=None):
        self.keep_ = {}
        for col in self.columns:
            freq = X[col].value_counts(normalize=True)
            self.keep_[col] = set(freq[freq >= self.min_freq].index)
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[col] = X[col].where(X[col].isin(self.keep_[col]), RARE_CODE)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _safe_ratio(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Add progress ratios for each semester present in X.

    TODO(FE): finalise definitions + justification; test each with
    evaluate.cv_evaluate before/after and log with evaluate.log_step.
    """

    SEMESTERS = {"1st": "s1", "2nd": "s2"}

    def fit(self, X, y=None):
        self.semesters_ = [
            s
            for s in self.SEMESTERS
            if f"Curricular units {s} sem (enrolled)" in X.columns
        ]
        return self

    def transform(self, X):
        X = X.copy()
        for s in self.semesters_:
            p, tag = f"Curricular units {s} sem", self.SEMESTERS[s]
            X[f"{tag}_approved_ratio"] = _safe_ratio(
                X[f"{p} (approved)"], X[f"{p} (enrolled)"]
            )
            X[f"{tag}_eval_pass_ratio"] = _safe_ratio(
                X[f"{p} (approved)"], X[f"{p} (evaluations)"]
            )
        return X

    @classmethod
    def new_columns(cls, stage: str) -> list:
        """Names of the columns this transformer adds at a given stage."""
        sems = {"enrollment": [], "sem1": ["s1"], "sem2": ["s1", "s2"]}[stage]
        return [f"{t}_{n}" for t in sems for n in ("approved_ratio", "eval_pass_ratio")]
