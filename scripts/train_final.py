"""Rebuild the deployed model without Jupyter: python scripts/train_final.py

Tunes config.FINAL_MODEL on the training split (same procedure as notebook 04,
section 8), fits it on all training students, scores the test set once and writes
models/best_pipeline.joblib + models/model_card.json. Takes a few minutes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, model_io, models  # noqa: E402


def main():
    X_train, X_test, y_train, y_test = data.load_split()
    result = models.train_final_model(X_train, y_train)
    folds = evaluate.cv_folds(
        result["pipe"], X_train, y_train, cv=evaluate.get_cv(), params=result["fit_params"]
    )
    cv_summary = evaluate.summarise_folds(folds, label="final")
    test = evaluate.holdout_report(result["pipe"], X_test, y_test, label="final")
    card = model_io.make_card(result, cv_summary, test, n_train=len(X_train))
    path = model_io.save_model(result["pipe"], card)
    print(f"Saved {path.relative_to(config.ROOT)}")
    print(f"params: {card['best_params']}")
    print(f"CV macro-F1 {card['cv_f1_macro_mean']:.4f} ± {card['cv_f1_macro_std']:.4f} | "
          f"test macro-F1 {test['f1_macro']:.4f} | test F1 Enrolled {test['f1_Enrolled']:.4f}")


if __name__ == "__main__":
    main()
