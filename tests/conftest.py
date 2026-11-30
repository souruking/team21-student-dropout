import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")  # headless plots in tests (no windows, works in CI)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def fake_xy():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(index=range(n))
    for col in config.NOMINAL:
        # mostly common codes + a few rare ones, to exercise RareCategoryGrouper
        X[col] = rng.choice([1, 2, 3, 4, 99], size=n, p=[0.4, 0.3, 0.2, 0.095, 0.005])
    for col in config.BINARY:
        X[col] = rng.integers(0, 2, n)
    for col in config.NUMERIC_ENROLLMENT:
        X[col] = rng.normal(100, 15, n)
    for prefix in ("1st", "2nd"):
        p = f"Curricular units {prefix} sem"
        enrolled = rng.integers(0, 8, n)  # includes zeros -> tests safe division
        approved = rng.binomial(enrolled, 0.7)
        X[f"{p} (credited)"] = rng.integers(0, 3, n)
        X[f"{p} (enrolled)"] = enrolled
        X[f"{p} (evaluations)"] = enrolled + rng.integers(0, 3, n)
        X[f"{p} (approved)"] = approved
        X[f"{p} (grade)"] = np.where(approved > 0, rng.uniform(10, 18, n), 0)
        X[f"{p} (without evaluations)"] = rng.integers(0, 2, n)
    X = X[config.ALL_FEATURES]
    y = pd.Series(rng.choice([0, 1, 2], size=n, p=[0.32, 0.18, 0.50]))
    return X, y
