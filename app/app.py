"""Academic Advisor Dashboard: streamlit run app/app.py

Enter what is known about a student at the end of their first semester; the app
returns the probability of each outcome (Dropout / Enrolled / Graduate), a dropout
risk level and a SHAP explanation of the prediction in plain language.

Model: models/best_pipeline.joblib (see models/model_card.json and notebook 04, §8).
Form options and example students: app/form_spec.json (scripts/make_app_spec.py).
Code labels: app/code_labels.json (UCI dataset 697 variable descriptions).
"""

import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # the pickled pipeline imports src.features
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

from src import config, explain, model_io  # noqa: E402

st.set_page_config(
    page_title="Academic Advisor Dashboard", page_icon="🎓", layout="wide"
)

APP_DIR = Path(__file__).resolve().parent
CLASSES = config.CLASS_NAMES

# dropout risk shown to the advisor; display thresholds on P(Dropout), not tuned
RISK_LEVELS = [
    (0.50, "High", "#c0392b"),
    (0.20, "Medium", "#d68910"),
    (0.0, "Low", "#1e8449"),
]

FIELD_LABELS = {
    "Marital status": "Marital status",
    "Application mode": "Application mode",
    "Application order": "Application preference (0 = first choice)",
    "Course": "Course",
    "Daytime/evening attendance": "Attendance",
    "Previous qualification": "Previous qualification",
    "Previous qualification (grade)": "Previous qualification grade (0–200)",
    "Mother's qualification": "Mother's qualification",
    "Father's qualification": "Father's qualification",
    "Mother's occupation": "Mother's occupation",
    "Father's occupation": "Father's occupation",
    "Admission grade": "Admission grade (0–200)",
    "Displaced": "Displaced",
    "Debtor": "Debtor",
    "Tuition fees up to date": "Tuition fees up to date",
    "Gender": "Gender",
    "Scholarship holder": "Scholarship holder",
    "Age at enrollment": "Age at enrollment",
    "Unemployment rate": "Unemployment rate (%)",
    "Inflation rate": "Inflation rate (%)",
    "GDP": "GDP growth",
    "Curricular units 1st sem (credited)": "1st sem: units credited",
    "Curricular units 1st sem (enrolled)": "1st sem: units enrolled",
    "Curricular units 1st sem (evaluations)": "1st sem: evaluations sat",
    "Curricular units 1st sem (approved)": "1st sem: units passed",
    "Curricular units 1st sem (grade)": "1st sem: grade average (0–20)",
    "Curricular units 1st sem (without evaluations)": "1st sem: units without evaluations",
}
ENGINEERED = {  # created inside the pipeline (src/features.py RatioFeatures)
    "s1_approved_ratio": "1st sem: share of enrolled units passed",
    "s1_eval_pass_ratio": "1st sem: units passed per evaluation sat",
    "s1_no_units_enrolled": "1st sem: no units enrolled",
}
GROUPS = {
    "Student & family": [
        "Gender",
        "Age at enrollment",
        "Marital status",
        "Displaced",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ],
    "Admission & finances": [
        "Course",
        "Daytime/evening attendance",
        "Application mode",
        "Application order",
        "Previous qualification",
        "Previous qualification (grade)",
        "Admission grade",
        "Scholarship holder",
        "Tuition fees up to date",
        "Debtor",
    ],
    "First semester": [c for c in config.SEM1],
}


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_model():
    return model_io.load_model()


@st.cache_resource
def plot_lock() -> threading.Lock:
    return threading.Lock()


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((APP_DIR / name).read_text(encoding="utf-8"))


pipe, card = load_model()
spec = load_json("form_spec.json")
labels = load_json("code_labels.json")
FIELDS = spec["fields"]
ECON_COLS = spec["economy_columns"]
ECON_OPTIONS = spec["economy_options"]
assert spec["input_columns"] == card["input_columns"], (
    "form_spec.json is out of date: run scripts/make_app_spec.py"
)


def code_label(col: str, code) -> str:
    code = str(int(code))
    if code == "-1":
        return "Other (rare)"
    return labels.get(col, {}).get(code, f"code {code}")


def key(col: str) -> str:
    return f"in::{col}"


# ------------------------------------------------------------------ state and presets
def economy_index(values: dict) -> int:
    for i, row in enumerate(ECON_OPTIONS):
        if all(abs(row[c] - values[c]) < 1e-6 for c in ECON_COLS):
            return i
    return int(np.argmax([row["n"] for row in ECON_OPTIONS]))


def set_values(values: dict):
    for col, field in FIELDS.items():
        v = values[col]
        if field["kind"] != "code":
            v = min(max(v, field["min"]), field["max"])
            v = int(v) if field["kind"] == "int" else float(v)
        st.session_state[key(col)] = v
    st.session_state["economy"] = economy_index(values)


def apply_preset(name: str):
    set_values(spec["presets"][name]["values"])
    st.session_state["preset"] = name


def reset_form():
    defaults = {c: f["default"] for c, f in FIELDS.items()}
    defaults.update(ECON_OPTIONS[int(np.argmax([r["n"] for r in ECON_OPTIONS]))])
    set_values(defaults)
    st.session_state["preset"] = None


if "economy" not in st.session_state:
    reset_form()


# ------------------------------------------------------------------ widgets
def field_widget(col: str):
    field, label = FIELDS[col], FIELD_LABELS[col]
    if field["kind"] == "code":
        options = list(field["options"])
        if (
            st.session_state[key(col)] not in options
        ):  # preset with a code unseen in training
            options.append(st.session_state[key(col)])
        if len(options) == 2 and set(options) == {0, 1}:
            st.radio(
                label,
                sorted(options),
                key=key(col),
                horizontal=True,
                format_func=lambda c, col=col: code_label(col, c),
            )
        else:
            st.selectbox(
                label,
                options,
                key=key(col),
                format_func=lambda c, col=col: code_label(col, c),
            )
    elif field["kind"] == "int":
        st.number_input(
            label,
            min_value=int(field["min"]),
            max_value=int(field["max"]),
            step=1,
            key=key(col),
        )
    else:
        st.number_input(
            label,
            min_value=float(field["min"]),
            max_value=float(field["max"]),
            step=0.1,
            format="%.2f",
            key=key(col),
        )


def student_row() -> pd.DataFrame:
    row = {col: st.session_state[key(col)] for col in FIELDS}
    row.update({c: ECON_OPTIONS[st.session_state["economy"]][c] for c in ECON_COLS})
    return pd.DataFrame([row])[card["input_columns"]]


def consistency_warnings(r: pd.Series) -> list:
    p = "Curricular units 1st sem"
    out = []
    if r[f"{p} (approved)"] > r[f"{p} (enrolled)"]:
        out.append("More units passed than enrolled.")
    if r[f"{p} (without evaluations)"] > r[f"{p} (enrolled)"]:
        out.append("More units without evaluations than units enrolled.")
    if r[f"{p} (approved)"] > 0 and r[f"{p} (grade)"] == 0:
        out.append(
            "Units passed but the grade average is 0 (in the data, the average covers passed units)."
        )
    if r[f"{p} (approved)"] == 0 and r[f"{p} (grade)"] > 0:
        out.append("No units passed but the grade average is above 0.")
    return out


# ------------------------------------------------------------------ explanation helpers
def pretty_feature(name: str) -> str:
    if name in ENGINEERED:
        return ENGINEERED[name]
    if name in FIELD_LABELS:
        return FIELD_LABELS[name]
    for col in config.NOMINAL:
        if name.startswith(col + "_"):
            return (
                f"{FIELD_LABELS.get(col, col)}: {code_label(col, name[len(col) + 1 :])}"
            )
    return name


def describe(name: str, value: float) -> str:
    """Plain-language statement of one model input's value."""
    if name in ("s1_approved_ratio", "s1_eval_pass_ratio"):
        return f"{ENGINEERED[name]} = {value:.0%}"
    if name == "s1_no_units_enrolled":
        return (
            "No units enrolled in the 1st semester"
            if value >= 0.5
            else "Enrolled in 1st-semester units"
        )
    for col in config.NOMINAL:
        if name.startswith(col + "_"):
            what = code_label(col, name[len(col) + 1 :])
            return f"{FIELD_LABELS.get(col, col)} is {'' if value >= 0.5 else 'not '}{what}"
    if name in config.BINARY:
        return f"{FIELD_LABELS[name]}: {code_label(name, round(value))}"
    return f"{FIELD_LABELS.get(name, name)} = {value:.3g}"


def explain_row(X_row: pd.DataFrame, cls: int):
    """-> (explanation with readable names for the plot, raw explanation for the text)."""
    exp = explain.explain_tree_model(pipe, X_row)[0, :, cls]
    return shap.Explanation(
        values=exp.values,
        base_values=exp.base_values,
        data=np.round(exp.data, 2),
        feature_names=[pretty_feature(n) for n in exp.feature_names],
    ), exp


# ------------------------------------------------------------------ page
st.title("Academic Advisor Dashboard")
st.caption(
    "Early warning after the first semester: how likely is a student to drop out, stay enrolled "
    "beyond the normal duration, or graduate, and why?"
)

with st.sidebar:
    st.header("Example students")
    st.caption("Real students from the held-out test set (not used for training).")
    for name, preset in spec["presets"].items():
        st.button(name, on_click=apply_preset, args=(name,), width="stretch")
    st.button("Reset to typical values", on_click=reset_form, width="stretch")
    if st.session_state.get("preset"):
        p = spec["presets"][st.session_state["preset"]]
        st.info(
            f"Loaded **{st.session_state['preset']}**. Actual outcome: **{p['true_outcome']}**."
        )

    st.header("About the model")
    tm = card["test_metrics"]
    st.markdown(
        f"* XGBoost, class-weighted, {card['n_model_features']} model inputs from "
        f"{len(card['input_columns'])} fields\n"
        f"* Trained on {card['n_train']:,} students (UCI dataset 697, Portugal)\n"
        f"* Test set (885 students): macro-F1 **{tm['f1_macro']:.2f}**, ROC-AUC **{tm['roc_auc_ovr']:.2f}**, "
        f"Dropout recall **{tm['recall_Dropout']:.2f}**, Enrolled recall **{tm['recall_Enrolled']:.2f}**"
    )
    st.caption(
        "A decision-support tool, not a decision. It learns from past cohorts of one institution; "
        "'Enrolled' (still studying after the normal duration) is the hardest outcome to predict. "
        "Gender and parental data influence predictions; review them critically."
    )

form_col, result_col = st.columns([1.05, 1], gap="large")

with form_col:
    st.subheader("Student information")
    tabs = st.tabs(list(GROUPS) + ["Economy"])
    for tab, (group, cols) in zip(tabs, GROUPS.items()):
        with tab:
            left, right = st.columns(2)
            for i, col in enumerate(cols):
                with left if i % 2 == 0 else right:
                    field_widget(col)
    with tabs[-1]:
        st.selectbox(
            "Economic context in the year of enrolment",
            range(len(ECON_OPTIONS)),
            key="economy",
            format_func=lambda i: (
                f"Unemployment {ECON_OPTIONS[i]['Unemployment rate']}%, inflation "
                f"{ECON_OPTIONS[i]['Inflation rate']}%, GDP {ECON_OPTIONS[i]['GDP']:+}"
            ),
        )
        st.caption(
            "Portuguese national indicators; they come in fixed combinations, one per enrolment year."
        )

X_row = student_row()
proba = pipe.predict_proba(X_row)[0]
pred = int(proba.argmax())
p_drop = float(proba[CLASSES.index("Dropout")])
level, color = next((lvl, c) for t, lvl, c in RISK_LEVELS if p_drop >= t)

with result_col:
    st.subheader("Prediction")
    for msg in consistency_warnings(X_row.iloc[0]):
        st.warning(msg)
    st.markdown(
        f"<div style='padding:0.8rem 1rem;border-radius:0.5rem;background:{color}1a;border-left:6px solid {color}'>"
        f"<span style='font-size:1.25rem;font-weight:600;color:{color}'>{level} dropout risk</span>"
        f"<br>Most likely outcome: <b>{CLASSES[pred]}</b> ({proba[pred]:.0%})</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    for i, cls in enumerate(CLASSES):
        st.progress(float(proba[i]), text=f"{cls}: {proba[i]:.0%}")
    st.caption("Risk level from P(Dropout): High ≥ 50%, Medium ≥ 20%, otherwise Low.")

    st.subheader("Why?")
    explain_cls = st.radio(
        "Explain the probability of", CLASSES, index=pred, horizontal=True
    )
    k = CLASSES.index(explain_cls)
    shown, raw = explain_row(X_row, k)

    order = np.argsort(-np.abs(raw.values))
    up = [i for i in order if raw.values[i] > 0][:3]
    down = [i for i in order if raw.values[i] < 0][:2]
    lines = [
        f"* ⬆ {describe(raw.feature_names[i], raw.data[i])} (+{raw.values[i]:.2f})"
        for i in up
    ]
    lines += [
        f"* ⬇ {describe(raw.feature_names[i], raw.data[i])} ({raw.values[i]:.2f})"
        for i in down
    ]
    st.markdown(
        f"**Main reasons for and against _{explain_cls}_:**\n" + "\n".join(lines)
    )

# full width, so the long input names stay readable on a projector
st.subheader(f"SHAP explanation: what moves this student's {explain_cls} score")
with plot_lock():  # draw and render one chart at a time (see plot_lock)
    fig = plt.figure(figsize=(10, 5.5))
    shap.plots.waterfall(shown, max_display=10, show=False)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
with st.expander("How to read this chart"):
    st.markdown(
        f"The chart starts from the model's average score for **{explain_cls}** (E[f(X)], bottom) and adds "
        "each input's contribution (SHAP value) until it reaches this student's score (f(x), top). Red bars "
        f"push towards {explain_cls}, blue bars push away. Scores are in log-odds; higher means more likely. "
        "Values on the left are this student's inputs in real units (for yes/no and category inputs, 1 = yes)."
    )
