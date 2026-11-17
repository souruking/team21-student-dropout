# Working on this repo

## Quick start (once)

```bash
git clone https://github.com/souruking/team21-student-dropout.git
cd team21-student-dropout
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `data.csv` from https://archive.ics.uci.edu/dataset/697/ into `data/raw/`, then:

```bash
python scripts/make_split.py       # same train/test split for everyone (random_state=42)
pytest -q                          # should pass
```

`deactivate` leaves the venv. Next time, just `source .venv/bin/activate`.

## Daily workflow

```bash
git switch main
git pull                                   # get the latest main
git switch -c <name>/<task>                # e.g. assem/ratio-features
```

Work, then check and save:

```bash
pytest -q
git add -A
git commit -m "Add ratio features with CV comparison"
git push -u origin <name>/<task>
```

Open a **pull request** on GitHub into `main`. Another team member reviews it and merges it. Delete the branch after the merge.

### Keep your branch up to date

```bash
git switch main && git pull
git switch <name>/<task>
git merge main                             # fix conflicts if any, then commit
```

### Useful commands

| Command | What it does |
|---|---|
| `git status` | What changed / what is staged |
| `git diff` | Exact line changes not yet staged |
| `git log --oneline -10` | Recent commits |
| `git branch -a` | All local and remote branches |
| `git restore <file>` | Discard local changes to a file |
| `git stash` / `git stash pop` | Park unfinished work / bring it back |
| `git branch -d <branch>` | Delete a merged local branch |

## Rules

- **Never push directly to `main`.** Streamlit Cloud deploys from it, so it must always pass `pytest -q`.
- **One owner per notebook** (notebooks merge badly):

  | Notebook | Owner |
  |---|---|
  | `01_eda`, `02_feature_engineering` | Assem |
  | `03_modelling_tuning`, `04_interpretability_shap` | Alisher |
  | `05_ablation_error_analysis` | Yelnur |

- **Shared code lives in `src/`**, never defined inside notebooks (the saved model must be able to import it).
- **Feature lists only in `src/config.py`.** Use `config.stage_columns(stage)`; don't retype columns.
- **Never commit** `data/`, `.venv/`, `models/` or `temp/` (already in `.gitignore`).
- **Clear commit messages.** They are evidence for the Individual Contribution Form.
