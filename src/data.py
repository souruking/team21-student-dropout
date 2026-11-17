"""
Loading, cleaning and the single train/test split.

Rule: the split is made ONCE and saved. All EDA, feature decisions and CV happen
on train.csv only.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path: Path = config.DATA_RAW) -> pd.DataFrame:
    """Read the UCI file, strip stray whitespace/tabs from column names, check schema"""

    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download data.csv from "
            "https://archive.ics.uci.edu/dataset/697/ into data/raw/..."
        )
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()

    missing = set(config.ALL_FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")
    return df


def split_xy(df: pd.DataFrame):
    """Separate features and integer-encoded target"""

    X = df[config.ALL_FEATURES].copy()
    y = df[config.TARGET].map(config.CLASS_TO_INT)
    if y.isna().any():
        raise ValueError(
            f"Unknown target labels: {df.loc[y.isna(), config.TARGET].unique()}"
        )
    return X, y.astype(int)


def make_split(df: pd.DataFrame, save: bool = True):
    """Stratified 80/20 holdout with a fixed seed; optionally save to data/processed/"""

    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    if save:
        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        train.to_csv(config.TRAIN_PATH, index=False)
        test.to_csv(config.TEST_PATH, index=False)
    return train, test


def load_split():
    """Load the saved split -> X_train, X_test, y_train, y_test"""

    if not config.TRAIN_PATH.exists():
        raise FileNotFoundError("Run `python scripts/make_split.py` first.")

    train = pd.read_csv(config.TRAIN_PATH)
    test = pd.read_csv(config.TEST_PATH)
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)

    return X_train, X_test, y_train, y_test
