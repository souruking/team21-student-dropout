"""Build app/form_spec.json for the Streamlit app: python scripts/make_app_spec.py

The deployed app has no access to data/ (it is not committed), so everything the
input form needs is precomputed here from the TRAINING split only:
  * dropdown options for each coded column (codes seen in training, most common first)
  * min / max / default (median or most common value) for every other input
  * the observed economic contexts (unemployment, inflation, GDP come in fixed
    combinations, one per enrolment year), so the form cannot create impossible ones
  * a few example students from the TEST split for the live demo (feature values only)

Re-run after changing the model's input columns (models/model_card.json).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, model_io  # noqa: E402

APP_DIR = config.ROOT / "app"
ECONOMY = ["Unemployment rate", "Inflation rate", "GDP"]
# test-set rows used as demo presets (selected in notebook 04, sections 8.5 and later checks)
PRESETS = {
    "A: sat no first-semester exams": 711,
    "B: strong start, nursing student": 346,
    "C: mixed first semester": 445,
    "D: on-track student": 681,
}


def _num(value):
    """JSON-friendly number: int when whole, else float rounded to 3 decimals."""
    value = float(value)
    return int(value) if value.is_integer() else round(value, 3)


def main():
    X_train, X_test, _, y_test = data.load_split()
    _, card = model_io.load_model()
    columns = card["input_columns"]

    fields = {}
    for col in columns:
        if col in ECONOMY:
            continue
        values = X_train[col]
        if col in config.NOMINAL or col in config.BINARY:
            options = [int(c) for c in values.value_counts().index]
            fields[col] = {"kind": "code", "options": options, "default": options[0]}
        else:
            is_int = (values % 1 == 0).all()
            fields[col] = {
                "kind": "int" if is_int else "float",
                "min": _num(values.min()),
                "max": _num(values.max()),
                "default": _num(round(values.median()) if is_int else values.median()),
            }

    economy = (
        X_train[ECONOMY].value_counts().rename("n").reset_index()
        .sort_values(ECONOMY[0]).to_dict(orient="records")
    )
    presets = {
        name: {
            "values": {c: _num(X_test.iloc[i][c]) for c in columns},
            "true_outcome": config.CLASS_NAMES[int(y_test.iloc[i])],
            "test_row": i,
        }
        for name, i in PRESETS.items()
    }
    spec = {
        "input_columns": columns,
        "fields": fields,
        "economy_columns": ECONOMY,
        "economy_options": [{k: _num(v) for k, v in row.items()} for row in economy],
        "presets": presets,
        "built_from": "data/processed/train.csv (ranges, defaults); test.csv (presets)",
    }
    path = APP_DIR / "form_spec.json"
    path.write_text(json.dumps(spec, indent=1))
    print(f"Wrote {path.relative_to(config.ROOT)}: {len(fields)} fields, "
          f"{len(economy)} economic contexts, {len(presets)} presets")


if __name__ == "__main__":
    main()
