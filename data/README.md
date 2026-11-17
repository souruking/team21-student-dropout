# Data

**Dataset:** Predict Students' Dropout and Academic Success (UCI #697)
**Source:** https://archive.ics.uci.edu/dataset/697/
**Citation:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
**Licence:** CC BY 4.0

## Setup
1. Download `data.csv` from the link above into `data/raw/`. The file is **semicolon-separated**.
2. From the repo root run `python scripts/make_split.py`. This creates `data/processed/train.csv` and `test.csv` (stratified 80/20 split, `random_state=42`).

## Shape
4,424 rows, 36 input features + `Target`. No missing values reported.

| Class | Count | Share |
|---|---|---|
| Graduate | 2,209 | 49.9% |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |

## Feature groups (defined in `src/config.py`)
| Group | Stage | Notes |
|---|---|---|
| Nominal codes (9) | enrollment | Integer-coded but unordered. Rare codes grouped, then one-hot encoded |
| Binary flags (8) | enrollment | Left as 0/1 |
| Numeric (7) | enrollment | Grades, age, application order, macro-economic indicators |
| Curricular units 1st sem (6) | sem1 | |
| Curricular units 2nd sem (6) | sem2 | |