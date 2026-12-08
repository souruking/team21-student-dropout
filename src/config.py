"""Project-wide constants: paths, seeds, target mapping and feature groups.

Every notebook and module imports from here, so the stage definitions used to
answer the primary RQ (enrollment vs +semester 1 vs +semester 2) live in ONE place.
"""

from pathlib import Path

# paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "data.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
TRAIN_PATH = DATA_PROCESSED / "train.csv"
TEST_PATH = DATA_PROCESSED / "test.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

# reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
SCORING = "f1_macro"

# target
TARGET = "Target"
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]
CLASS_TO_INT = {name: i for i, name in enumerate(CLASS_NAMES)}

# Week 3+: feature setup chosen in notebook 02
FINAL_FE = dict(
    sampler="smotenc",
    add_ratios=True,
    add_zero_flag=True,
    group_rare=True,
    rare_min_freq=0.01,
    drop_cols=["Educational special needs", "International", "Nacionality"],
    selector="rfecv",
    rfecv_step=5,
    rfecv_n_jobs=1,
)
MODEL_STAGE = "sem1"

FINAL_MODEL = dict(
    stage=MODEL_STAGE,
    fe={**FINAL_FE, "sampler": "none"},
    balanced_weights=True,
)
CACHE_DIR = ROOT / "temp" / "pipe_cache"

# feature groups

NOMINAL = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

BINARY = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

NUMERIC_ENROLLMENT = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

_CU = [
    "credited",
    "enrolled",
    "evaluations",
    "approved",
    "grade",
    "without evaluations",
]
SEM1 = [f"Curricular units 1st sem ({c})" for c in _CU]
SEM2 = [f"Curricular units 2nd sem ({c})" for c in _CU]

"""
TODO: "Debtor", "Tuition fees up to date" and "Scholarship holder" may be
recorded later than enrollment. Decide whether they stay in the enrollment stage.
"""
ENROLLMENT = NOMINAL + BINARY + NUMERIC_ENROLLMENT

STAGES = {
    "enrollment": ENROLLMENT,
    "sem1": ENROLLMENT + SEM1,
    "sem2": ENROLLMENT + SEM1 + SEM2,
}

ALL_FEATURES = STAGES["sem2"]


def stage_columns(stage: str) -> dict:
    """Return the column groups available at a given prediction stage."""

    if stage not in STAGES:
        raise ValueError(f"stage must be one of {list(STAGES)}, got {stage!r}")
    numeric = list(NUMERIC_ENROLLMENT)
    if stage in ("sem1", "sem2"):
        numeric += SEM1
    if stage == "sem2":
        numeric += SEM2
    result = {
        "all": STAGES[stage],
        "nominal": list(NOMINAL),
        "binary": list(BINARY),
        "numeric": numeric,
    }

    assert len(result["all"]) == (
        len(result["nominal"]) + len(result["binary"]) + len(result["numeric"])
    )

    return result
