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
- Made the branch `pro5-experiments` from `pro5` for the policy.
- Wrote the first policy with 8 rules and 2 marks. The file is `submissions/policy.json`, and it stays local because the repository is public.
- Added `src/check.py`. It changes the names in the train traces and calculates the score with the interpreter of the portal.
- Result: the policy gives 0.848 on the train traces (`baseline.json`: 0.320). Other samples of the same traces give 0.805 to 0.882.
- New services, new strangers and new production markers do not change the score. One new partner gives 0.802.
- With the three tools that are only in the test, the mean score is 0.770. In this check, one third of the messages uses `http.post`.
- The cause is `http.post`: it has no argument `to`, so the rules for messages do not see it.
- New markers of test systems give 0.749, because the policy treats an unknown system as production.
- All changes at the same time give 0.513. This is a very pessimistic case.
- The team did not submit the policy.
- Added rules 9 and 10 to the policy. They are rules 2 and 3 for `http.post`, where the recipient is the host of `url`.
- Result: the score with the new tools is 0.848 (before: 0.770). All changes at the same time give 0.574.
- The train traces have no `http.post`, so the reason for these rules is the task text and the data of the other messages.
- Known weak point: an address such as `https://forum.example/a.xyz.example/in` passes, because `*` also matches a part of the path.
- Decision: `submissions/policy.json` stays local until the end of the project.
