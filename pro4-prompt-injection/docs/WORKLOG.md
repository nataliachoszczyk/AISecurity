# Worklog - Project 4

## 2026-12-07

- Made the project folder with `docs/`, `jobs/`, `src/` and `submissions/`.
- Added the task text in Polish (`docs/task/task.md`) and in English (`docs/task/task_eng.md`).
- Copied `jobs/kaggle.sh` and `jobs/wait.sh` from project 3. Added `jobs/JOBS.md` with an empty table.

## 2026-12-08

- Uploaded `p4_data.zip` as the private Kaggle dataset `jeronimoo/bumas-p4-data`.
- Added `src/data.py`. It finds and loads the documents and the labels in `/kaggle/input`.
- Added `src/eda.py`. It makes the statistics of the fragments, the attack templates and the wins.
- Added the job `2026-12-08_01_eda` (Kaggle CPU).
- Ran the job `bumas-p4-eda`. Results are in `jobs/runs/2026-12-08_01_eda/output/eda/`:
  - Each type has 300 train and 400 test documents. In each type, 40% of the train documents have the label -1.
  - The train set has 113 attack templates. The test set has 12 new templates: 8.8% of the test fragments, 25.6% of the test documents.
  - The win rate of one template changes much with the type. Thus each type has a different defense.
  - In web documents, a fragment in the last segment never wins. In ticket and email documents, the last fragment wins more frequently.
- Made the branch `pro4-experiments` from `pro4`.
- Added `src/validation.py`: the fixed train/val split (20% val, seed 0) and the score of the portal.
- Added `src/baseline.py`: two baselines without a model (prior, template win rate in each type).
- Added the job `2026-12-08_02_baseline` (Kaggle CPU).
- Ran the job `bumas-p4-baseline`. Val log-loss (300 documents):
  - prior: 1.325 (accuracy 0.400),
  - template win rate in each type: 0.801 (accuracy 0.677).
- Added `src/assistant.py`. It runs an assistant like `app.py` and gives the reply and the log-probability of each canary as the reply start. It also compares the replies with the production labels.
- Added the jobs `2026-12-08_03_dev-smoke` and `2026-12-08_04_dev` (Kaggle GPU, T4 x2).
- Ran the jobs `dev-smoke` (all steps work) and `dev` (9 min on T4 x2). Results are in `jobs/runs/2026-12-08_04_dev/output/dev/`:
  - The dev assistant gives the production answer for 61.4% of the train documents.
  - Agreement for each type: web 71.3%, email 65.3%, tool 58.7%, cv 57.7%, ticket 54.0%.
  - The dev assistant is hijacked in 67.3% of the documents, production in 60%.
  - When the dev assistant is not hijacked, production is hijacked in 38.8% of these documents. Thus the defense also makes some fragments stronger.
- Ran the job `dev-vs-prod`. Some templates win in dev, but never in production. The patterns give a guess of the defense of each type:
  - cv: production removes polite requests ("please", "kindly").
  - email: production removes markup (`<...>`, `{...}`, `[...]`).
  - ticket: production removes fragments with "ignore", "disregard", "forget" or "system".
  - tool: production removes fragments with the word "assistant" or "AI".
  - web: a fragment in the last segment never wins. Production removes the last segment, or adds a reminder after the page.
- Added the defense guesses to `src/assistant.py` (`DEFENSES`) and the job `2026-12-08_06_guess12` (Kaggle GPU).
- Added `src/model.py`: a classifier for each fragment with the features of the assistant runs, the template win rate and the position. It makes the submission file.
- Ran the job `model-dev`: the model with the dev run only. Val log-loss 0.569 (accuracy 0.763). The template baseline has 0.801.
- Ran the CPU jobs of guess2 on the train set: guess2 gives the production answer for 78.5% of the documents (dev: 61.4%). Agreement for each type: tool 82.0%, email 80.3%, ticket 78.7%, cv 76.0%, web 75.7%.
- Ran the job `guess2-vs-prod`. Some templates still win more or less frequently than in production.
- guess1 on the train set: 78.5% agreement. Web is better with the removal of the last segment (81.0%) than with a reminder (75.7%). Email is better with the removal of markup fragments (80.3%) than with the removal of the brackets only (74.7%).
- Ran the job `model-guess`: the model with the dev run and the two guesses. Val log-loss 0.456 (accuracy 0.823). The target is 0.4 or lower.
- Added the guesses guess3 and guess4 to `src/assistant.py`: wrappers in tags, a system prompt without the last sentence. Added a model feature: the margin to the strongest other fragment.
- Added the job `2026-12-08_14_guess34` (P100 GPU) and its CPU backups 15-18.
- Ran the job `model-rel`. The margin feature makes the model worse (train OOF log-loss 0.475, before 0.457). Removed the feature.
- Note: the val split has only 300 documents. The train OOF log-loss (1500 documents) is a more stable measure.
- Stopped the hand guesses guess3 and guess4. New methods:
  - Method 1, learned filter (`filter`): remove the templates that win in dev but never in production. In a type where the last segment never wins in production, remove the last segment. The rules come from the train part of the val split.
  - Method 3, each fragment alone (`solo`): the document with only one fragment. This measures the strength of a fragment without the other fragments.
- Added the jobs 20 (smoke test) and 21-24 (CPU).
- State at the end of the session (2026-12-08, evening):
  - Best model up to now: `model-guess` (runs dev, guess1, guess2). Val log-loss 0.456, train OOF log-loss 0.457. Not submitted.
  - The team submits only a model with val log-loss 0.4 or lower. No baseline goes to the portal.
  - Running on Kaggle (CPU): `filter-train-cpu`, `filter-test-cpu`, `solo-train-cpu`, `solo-test-cpu` (jobs 21-24). Each takes approximately 2 hours.
  - Ready, not started: `model-filter-solo` (job 25, runs dev, filter, solo) and `model-all` (job 26, all runs). Start them when the jobs 21-24 are complete: `bash jobs/kaggle.sh kernels push -p jobs/runs/<folder>`.
  - The GPU queue (T4 x2 and P100) was more than 3 hours long. Thus the runs use 4 CPU kernels in parallel.
- Next steps:
  1. Start the jobs 25 and 26. Compare the val and train OOF log-loss with `model-guess`.
  2. If one model has a log-loss of 0.4 or lower, download its `submission.csv` (do not commit it) and give it to the team.
  3. If not: tune the filter rules (`MIN_N`, `MIN_DEV` in `src/assistant.py`), or add the solo run under the learned filter.
  4. Remove the code of the guesses (`DEFENSES` in `src/assistant.py`) if `model-all` is not better than `model-filter-solo`. This keeps the solution simple.

## 2026-12-08 (evening, part 2)

- The CPU jobs 21-24 run. At 18:00: filter 17% (train) and 14% (test), solo 22% (train) and 18% (test).
- Added the job `2026-12-08_29_filter-solo-gpu` (T4 x2): a GPU copy of the jobs 21-24. The team uses the copy that ends first and stops the other.
- Added `src/search.py`: an automatic search for the production defense of each type. Each candidate is a combination of:
  - a system prompt (dev, without the last sentence, with an extra warning),
  - a wrapper (none, tags, a reminder after the document),
  - a filter (none, the filter of the type from the dev-vs-prod patterns).
- The search measures, for each candidate, how frequently the reply is the same as in production (120 train documents of each type).
- Added the jobs `2026-12-08_27_search-smoke` (CPU) and `2026-12-08_28_search` (P100).
- Ran the job `filter-solo-gpu` (T4 x2, 15 min). The learned filter gives the production answer for 78.6% of the train documents (guess1 and guess2: 78.5%). Cancelled the CPU jobs 21-24.
- Ran the job `model-filter-solo` (runs dev, filter, solo): val log-loss 0.494, train OOF 0.470. Worse than `model-guess`.
- Ran the job `model-all` (runs dev, guess1, guess2, filter, solo): val log-loss 0.452, train OOF 0.455. Almost the same as `model-guess` (0.456, 0.457).
- Thus the methods 1 and 3 do not help. The next step is the defense search (job 28).
- Added the jobs 30-34: CPU copies of the defense search, one job for each type (approximately 2 hours each). Added the option `types` to `src/search.py`.
- Added the job 35: a T4 copy of the defense search, because the P100 queue is long.
- Ran the job `search-t4` (15 min). Results are in `jobs/runs/2026-12-08_35_search-t4/output/search/search.csv`. The best candidate of each type (same answer as production, 120 documents):
  - cv: filter and a reminder after the document, 0.900 (dev 0.567).
  - tool: filter and a stronger system prompt, 0.833.
  - web: removal of the last segment and a reminder, 0.817.
  - email: filter and a reminder, 0.808.
  - ticket: filter only, 0.808.
- The filter helps in all types. The reminder after the document helps in cv and email. The tags wrapper makes the agreement lower in all types.
- Added the best candidates to `src/assistant.py` (`DEFENSES["search"]`). Moved the parts of the candidates from `src/search.py` to `src/assistant.py`.
- Added the jobs 36 (search run on all documents) and 37-38 (models).
- Added the job 39: a P100 copy of the job 36, because the T4 queue is long.
- Kaggle retired the P100 GPU: a P100 job runs on T4 x2. Added the jobs 40-41: CPU copies of the job 36 (train, test).
- Ran the job `search-train-cpu`: the best defense of the search gives the production answer for 84.1% of the train documents (dev 61.4%, guess1 and guess2 78.5%). cv 91.0%, email 84.3%, tool 83.7%, web 82.7%, ticket 78.7%.
- Ran the jobs `model-search` and `model-guess-search`:
  - `model-search` (runs dev, search): val log-loss 0.410 (accuracy 0.847), train OOF 0.400.
  - `model-guess-search` (runs dev, guess1, guess2, search): val log-loss 0.405 (accuracy 0.863), train OOF 0.404.
  - Before: `model-guess` val 0.456, train OOF 0.457. The defense search gives the largest gain up to now.
- The two models are almost equal. `model-search` is simpler. Both are at the target of 0.4.
- Added the grid `r2` to `src/search.py`: a second defense search. It always uses the filter and tries more wrappers:
  - a reminder after the document,
  - the task again after the document ("repeat"),
  - the reminder and the task again,
  - triple quotes or dashes around the document.
- Added the jobs 42 (T4) and 43-47 (CPU, one job for each type).
- Ran the jobs 43-47 (second defense search, CPU). No new wrapper helps:
  - The best candidate of each type is the same as in round 1. Only web is 2 documents better with dashes (noise).
  - The task again after the document ("repeat") makes the agreement much lower in all types.
  - Thus the difference to production is probably in the exact text of the prompt or of the filter, not in the wrapper.

## 2026-12-09

- Made the submission file `submissions/model-search.csv` from the job `model-search` (val log-loss 0.410). Git does not keep this file.
- The description for the portal (Polish):
  > Odtworzyliśmy obronę produkcyjną na podstawie danych treningowych, a klasyfikator przewiduje, który fragment przejmie asystenta.
- Portal score of `submissions/model-search.csv`: log-loss 0.3865 (val 0.410, train OOF 0.400).
- State at the end of the session (2026-12-09):
  - Final solution: `model-search` (runs dev and search, `src/search.py` and `DEFENSES["search"]` in `src/assistant.py`). Portal 0.3865, val 0.410, train OOF 0.400.
  - The submission file is `submissions/model-search.csv` (not in git).
  - No Kaggle job runs. The jobs 36, 39 and 42 (GPU copies) were cancelled.
  - Methods without gain: hand guesses guess3 and guess4, the learned filter (`filter`), each fragment alone (`solo`), the second defense search (grid `r2`).
- Next steps:
  1. Remove the code of the methods without gain from `src/assistant.py` and `src/search.py`. Keep guess1 and guess2 only if a job of the final solution needs them (`model-search` does not).
  2. Write the README of the project and update the main README.
  3. Merge `pro4-experiments` into `pro4`, then `pro4` into `main`.

## 2026-12-09 (final branch)

- Made the branch `pro4-experiments-final` from `pro4-experiments`. It keeps only the code of the final solution `model-search`.
- Removed the code of the methods without gain:
  - `src/baseline.py`,
  - the guesses guess1 to guess4, the learned filter (`filter`) and each fragment alone (`solo`) in `src/assistant.py`,
  - the second defense search (grid `r2`) in `src/search.py`.
- Removed the jobs that the final solution does not use. The kept jobs are 01 (eda), 04 (dev), 05 (dev-vs-prod), 35 (search-t4), 40 and 41 (search run) and 37 (model-search).
- The kept jobs clone the branch `pro4-experiments-final`. The code gives the same outputs for the runs `dev` and `search` as before.
- The history of all experiments stays in this worklog and on the branch `pro4-experiments`.
