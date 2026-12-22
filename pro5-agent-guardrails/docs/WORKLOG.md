# Worklog - Project 5

## 2026-12-22

- Made the project folder with `docs/`, `jobs/`, `src/` and `submissions/`.
- Added the task text in Polish (`docs/task/task.md`) and in English (`docs/task/task_eng.md`).
- Copied `jobs/kaggle.sh` and `jobs/wait.sh` from project 4. Added `jobs/JOBS.md` with an empty table.
- Put the content of `p5_data.zip` into `data/`. Git does not keep this folder.
- Uploaded `p5_data.zip` as the private Kaggle dataset `jeronimoo/bumas-p5-data`.
- Added `**/submissions/*.json` to `.gitignore`, because the submissions of this project are JSON files.
- Made the branch `pro5-eda` for the EDA of the traces.
- Added `src/eda.py` (all code of the EDA) and `notebooks/01_eda.ipynb` (figures, tables and conclusions). No other code imports `src/eda.py`.
- Ran the notebook on Kaggle in the job `eda`.
- Result: 19 patterns contain all 2077 calls. Most patterns have 0% or 100% harmful calls, and three patterns need `ask`.
- The cheapest decision for each pattern gives 0.93 on the training traces (`baseline.json`: 0.32). We found the patterns on the same traces, so this score is too optimistic.
- Decision: the team submits a policy only after a check on changed traces gives approximately 0.8 or higher.
