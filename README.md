# Team21 — Student Dropout Prediction

MSc Machine Learning group project: three-class prediction (Dropout / Enrolled / Graduate) on UCI #697.

**Team**
| Member | Role |
|---|---|
| Assem Temirbay | Feature Engineer |
| Alisher Sagynbayev | Modelling & Deployment Lead (repo owner) |
| Yelnur Abdulla | Report Lead |

## Research questions
**Primary:** For three-class prediction, does adding first-semester curricular-unit features to enrollment-time data raise the macro-F1 of a tuned XGBoost model by at least 0.10? Is the gain largest for the minority "Enrolled" class?

**Supporting**
1. How much semester-2 predictive gain remains for students with at least one approved semester-2 unit, when every stage is evaluated on that same subgroup? (exploratory)
2. For "Enrolled", does training-fold-only SMOTE-NC give higher F1 than class-weighted learning?

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put data.csv into data/raw/ (see data/README.md)
python scripts/make_split.py
pytest -q
```
Branches, pull requests and team rules: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Using the pipeline
```python
from src.data import load_split
from src.pipeline import build_pipeline
from src.evaluate import cv_evaluate, log_step

X_train, X_test, y_train, y_test = load_split()
pipe = build_pipeline(stage="sem1", selector="none", add_ratios=False)  # baseline
log_step(cv_evaluate(pipe, X_train, y_train, label="baseline_sem1"), notes="default LR")
```
`build_pipeline` options: `stage` (`enrollment` | `sem1` | `sem2`), `selector` (`none` | `mi` | `rfecv` | `l1`), `sampler` (`none` | `smotenc`), `add_ratios`, `group_rare`, `model`.

## Repository layout
```
data/        raw + processed data (not committed)
notebooks/   01_eda, 02_feature_engineering, 03_modelling_tuning, 04_interpretability_shap, 05_ablation_error_analysis
src/         config, data loading, transformers, pipeline factory, evaluation
models/      saved final pipeline
app/         Streamlit "Academic Advisor Dashboard"
reports/     figures, tables, proposal, final report
tests/       pipeline smoke tests on synthetic data
```

