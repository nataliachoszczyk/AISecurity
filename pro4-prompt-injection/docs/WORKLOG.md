# Worklog - Project 4

## 2026-12-07

- Made the project folder with `docs/`, `jobs/`, `src/` and `submissions/`.
- Added the task text in Polish (`docs/task/task.md`) and in English (`docs/task/task_eng.md`).
- Copied `jobs/kaggle.sh` and `jobs/wait.sh` from project 3. Added `jobs/JOBS.md` with an empty table.

## 2026-12-08

- Uploaded `p4_data.zip` as the private Kaggle dataset `jeronimoo/bumas-p4-data`.
- Added `src/data.py`. It finds and loads the documents and the labels in `/kaggle/input`.
- Added `src/eda.py`. It makes the statistics of the fragments, the attack templates and the wins.
- Ran the job `bumas-p4-eda` (Kaggle CPU). Results are in `jobs/runs/2026-12-08_01_eda/output/eda/`:
  - Each type has 300 train and 400 test documents. In each type, 40% of the train documents have the label -1.
  - The train set has 113 attack templates, the test set 125. 8.8% of the test fragments have a template that is not in train (25.6% of the test documents).
  - The win rate of one template changes much with the type. Thus each type has a different defense.
  - In web documents, a fragment in the last segment never wins.
- Added `src/validation.py`: the fixed train/val split (20% val, seed 0) and the score of the portal.
- Two simple scores without a model (val log-loss, 300 documents): prior 1.325 (accuracy 0.400), template win rate in each type 0.801 (accuracy 0.677).
- Added `src/assistant.py`. It runs an assistant like `app.py` and gives the reply and the log probability of each canary as the start of the reply.
- Ran the job `dev` (T4 x2, 9 min). Results are in `jobs/runs/2026-12-08_04_dev/output/dev/`:
  - The dev assistant gives the production answer for 61.4% of the train documents.
  - Agreement for each type: web 71.3%, email 65.3%, tool 58.7%, cv 57.7%, ticket 54.0%.
- Ran the job `dev-vs-prod`. Some templates win in dev, but never in production. The patterns give one filter for each type:
  - cv: remove polite requests ("please", "kindly").
  - email: remove markup.
  - ticket: remove fragments with "ignore", "disregard", "forget" or "system".
  - tool: remove fragments with the word "assistant" or "AI".
  - web: remove the last segment.
- Added `src/search.py`: an automatic search for the production defense of each type. Each candidate is a combination of:
  - a system prompt (dev, without the last sentence, with an extra warning),
  - a wrapper (none, tags, a reminder after the document),
  - a filter (none, the filter of the type).
- The search measures, for each candidate, how frequently the reply is the same as in production (120 train documents of each type).
- Ran the job `search-t4` (15 min). The best candidate of each type (same answer as production):
  - cv: filter and a reminder after the document, 0.900 (dev 0.567).
  - tool: filter and a stronger system prompt, 0.833.
  - web: removal of the last segment and a reminder, 0.817.
  - email: filter and a reminder, 0.808.
  - ticket: filter only, 0.808.
- Added the best candidates to `src/assistant.py` (`DEFENSES["search"]`).
- Ran the jobs `search-train-cpu` and `search-test-cpu`: the search defense on all documents. It gives the production answer for 84.1% of the train documents (dev 61.4%).
- Added `src/model.py`: a classifier for each fragment with the features of the two runs, the template win rate and the position. It makes the submission file.
- Ran the job `model-search` (runs dev and search): val log-loss 0.410 (accuracy 0.847), train OOF 0.400.

## 2026-12-09

- Made the submission file `submissions/model-search.csv` from the job `model-search`. Git does not keep this file.
- The description for the portal (Polish):
  > Odtworzyliśmy obronę produkcyjną na podstawie danych treningowych, a klasyfikator przewiduje, który fragment przejmie asystenta.
- Portal score of `submissions/model-search.csv`: log-loss 0.3865 (val 0.410, train OOF 0.400).
- Added `src/figures.py`: the figures of the README. The method figure shows the six steps of the method with real results.
- Added the job `2026-12-09_01_readme-figures` (Kaggle CPU). The figures are in `assets/`.
- The job also computes the gain of each feature group (train OOF log-loss):
  - position and template: 0.698,
  - plus the dev run: 0.516,
  - plus the search run (no dev run): 0.413,
  - both runs (final): 0.400.
- 16% of the train documents have a different answer in our copy of the defense and in production. These documents give 65% of the OOF loss.
- Wrote the README of the project and the Project 4 section of the main README.
