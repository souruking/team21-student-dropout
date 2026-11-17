"""Create the one-and-only train/test split.

Usage (from repo root):  python scripts/make_split.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import load_raw, make_split  # noqa: E402

if __name__ == "__main__":
    df = load_raw()
    train, test = make_split(df, save=True)
    print(f"Raw: {df.shape} | train: {train.shape} | test: {test.shape}")
    print("Train class share:\n", train[config.TARGET].value_counts(normalize=True).round(3))
    print(f"Saved to {config.DATA_PROCESSED}")
