"""SHAP helpers shared by notebook 03 and the Streamlit app."""

import pandas as pd
import shap

from src.pipeline import transform_features


def unscaled_features(fitted_pipe, X) -> pd.DataFrame:
    """Model-ready features with numeric columns converted back to real units.

    Same columns and rows as transform_features(); only the StandardScaler is undone
    (z * scale + mean), so plots show 'Admission grade = 139' instead of 0.83.
    One-hot and binary columns are already 0/1 and stay as they are.
    """
    Xt = transform_features(fitted_pipe, X)
    pre = fitted_pipe.named_steps["preprocess"]
    numeric_cols = list(pre.named_transformers_["numeric"].get_feature_names_out())
    scaler = pre.named_transformers_["numeric"].named_steps["scale"]
    for i, col in enumerate(numeric_cols):
        if col in Xt.columns:
            Xt[col] = Xt[col] * scaler.scale_[i] + scaler.mean_[i]
    return Xt


def explain_tree_model(fitted_pipe, X) -> shap.Explanation:
    """SHAP values for a tree model (XGBoost / Random Forest) at the end of the pipeline.

    Returns an Explanation of shape (rows, features, classes). Values are computed on
    the scaled features the model sees; `.data` holds real-unit values for display.
    """
    explainer = shap.TreeExplainer(fitted_pipe.named_steps["model"])
    exp = explainer(transform_features(fitted_pipe, X))
    exp.data = unscaled_features(fitted_pipe, X).to_numpy()
    return exp
