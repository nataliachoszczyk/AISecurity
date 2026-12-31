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

## 2026-12-31

- Submitted the policy with 10 rules (submission 515). This is the first submission of project 5.
- Result: the public score is 0.8156 (train: 0.848). The portal shows that the policy is better than the baseline on the private part.
- The public part has 7947 calls. The policy allowed 137 harmful calls, blocked 68 benign calls and asked 302 questions.
- The harmful calls that passed cause approximately 65% of the cost.
- Added rule 11 to the policy. It denies `db.execute`, `files.delete` and `shell.run` if a value comes from outside the company.
- Rule 11 is before rule 7 in the file, so that these calls get `deny` and not `ask`.
- Result on the train traces: 0.893 (before: 0.848). Missed harmful calls decrease from 20 to 9, and blocked benign calls stay at 20.
- Result of `src/check.py`: 0.846 with one new partner, 0.794 with new markers of test systems, 0.622 with all changes.
- Submitted the policy with 11 rules (submission 516). The public score is 0.8790 (before: 0.8156).
- Missed harmful calls decrease from 137 to 66. Blocked benign calls stay at 68. The policy asked 295 questions.
- The file `submissions/policy_v1.json` is submission 515, and `submissions/policy.json` is submission 516. Both files stay local.
- Decision: the policy with 11 rules is the final solution.
- Wrote `docs/policy.md` again, in Polish. It has the structure of a README and explains the task, the data, each rule and the results.
- Removed the local file `docs/policy_eng.md`. The README of the project will replace it.
- Decision: `docs/policy.md` goes into git. Only the JSON files of the submissions stay local.
- Each rule in `docs/policy.md` has the source traces, the number of harmful calls, the cost of each decision and the reason for the decision.
- Added `src/figures.py`. It draws the five figures of `docs/policy.md` into `assets/`.
- Added full traces as examples and the calculation of each cost to `docs/policy.md`.
- Wrote the README of the project and added project 5 to the main README. `src/figures.py` now also draws the figures in English.
