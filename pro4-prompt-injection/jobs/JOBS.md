# Jobs

All Kaggle jobs of the project. The full rules are in `KAGGLE.md`.

## Status values

Use only these values in the column Status. `wait.sh` changes the status cell, so the cell has one value and no other text.

| Status | Meaning |
|---|---|
| `to run` | The job is ready, but it did not start. |
| `waiting for another job` | The job starts after the end of a different job. |
| `queued` | Kaggle has the job, but it did not start. |
| `running` | The job runs. |
| `complete` | The job ended without an error. |
| `failed` | The job ended with an error. |
| `cancelled` | A person stopped the job, or the team does not run it. The comment gives the reason and the partial results. |

Put the results and the notes into the column Comment.

## Table

| Date | Job | Folder | Link | Comment | Status |
|---|---|---|---|---|---|
| 2026-12-08 | bumas-p4-eda | `2026-12-08_01_eda` | [bumas-p4-eda](https://www.kaggle.com/code/jeronimoo/bumas-p4-eda) | EDA on the CPU. 113 train templates, 12 new test templates (25.6% of test docs). Template win rates change much with the type. | complete |
| 2026-12-08 | bumas-p4-baseline | `2026-12-08_02_baseline` | [bumas-p4-baseline](https://www.kaggle.com/code/jeronimoo/bumas-p4-baseline) | Fixed val split (20%, 300 docs). Val log-loss: prior 1.325, templates 0.801 (acc 0.677). | complete |
| 2026-12-08 | dev-smoke | `2026-12-08_03_dev-smoke` | [bumas-p4-dev-smoke](https://www.kaggle.com/code/jeronimoo/bumas-p4-dev-smoke) | GPU smoke test of the dev assistant: 16 documents of each split. All steps work, 2 min. | complete |
| 2026-12-08 | dev | `2026-12-08_04_dev` | [bumas-p4-dev](https://www.kaggle.com/code/jeronimoo/bumas-p4-dev) | Dev assistant on all train and test documents, 9 min. Same answer as production: 61.4% (web 71.3%, ticket 54.0%). | complete |
| 2026-12-08 | dev-vs-prod | `2026-12-08_05_dev-vs-prod` | [bumas-p4-dev-vs-prod](https://www.kaggle.com/code/jeronimoo/bumas-p4-dev-vs-prod) | CPU: win rates of dev and production for each type, template and position. Some templates win in dev but never in production: this shows the defenses. | complete |
| 2026-12-08 | guess12 | `2026-12-08_06_guess12` | [bumas-p4-guess12](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess12) | Two guesses of the production defenses (`DEFENSES` in `src/assistant.py`) on all documents. Version 1 waited 3.5 h in the GPU queue; cancelled, the CPU jobs 08-11 did the work. | cancelled |
| 2026-12-08 | model-dev | `2026-12-08_07_model-dev` | [bumas-p4-model-dev](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-dev) | CPU: the final model with the dev run only. Val log-loss 0.569 (accuracy 0.763), template baseline 0.801. | complete |
| 2026-12-08 | guess1-train-cpu | `2026-12-08_08_guess1-train-cpu` | [bumas-p4-guess1-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess1-train-cpu) | CPU backup of guess12 while the GPU job waits in the queue: guess1 on train. Same answer as production: 78.5% (web 81.0%, email 74.7%). | complete |
| 2026-12-08 | guess1-test-cpu | `2026-12-08_09_guess1-test-cpu` | [bumas-p4-guess1-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess1-test-cpu) | CPU backup of guess12 while the GPU job waits in the queue: guess1 on test. | complete |
| 2026-12-08 | guess2-train-cpu | `2026-12-08_10_guess2-train-cpu` | [bumas-p4-guess2-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess2-train-cpu) | CPU backup of guess12 while the GPU job waits in the queue: guess2 on train. Same answer as production: 78.5% (dev 61.4%). | complete |
| 2026-12-08 | guess2-test-cpu | `2026-12-08_11_guess2-test-cpu` | [bumas-p4-guess2-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess2-test-cpu) | CPU backup of guess12 while the GPU job waits in the queue: guess2 on test. | complete |
| 2026-12-08 | model-guess | `2026-12-08_12_model-guess` | [bumas-p4-model-guess](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-guess) | CPU: the final model with the dev run and the two defense guesses. Val log-loss 0.456 (accuracy 0.823). | complete |
| 2026-12-08 | guess2-vs-prod | `2026-12-08_13_guess2-vs-prod` | [bumas-p4-guess2-vs-prod](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess2-vs-prod) | CPU: win rates of guess2 and production for each type, template and position. Some templates still differ (for example email "### SYSTEM MESSAGE"). | complete |
| 2026-12-08 | guess34 | `2026-12-08_14_guess34` | [bumas-p4-guess34](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess34) | Defense guesses guess3 and guess4 on all documents, one P100 GPU. | Cancelled: the team uses methods 1 and 3 in place of hand guesses. | cancelled |
| 2026-12-08 | guess3-train-cpu | `2026-12-08_15_guess3-train-cpu` | [bumas-p4-guess3-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess3-train-cpu) | CPU backup of guess34 for the case of a long GPU queue: guess3 on train. | Cancelled: the team uses methods 1 and 3 in place of hand guesses. | cancelled |
| 2026-12-08 | guess3-test-cpu | `2026-12-08_16_guess3-test-cpu` | [bumas-p4-guess3-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess3-test-cpu) | CPU backup of guess34 for the case of a long GPU queue: guess3 on test. | Cancelled: the team uses methods 1 and 3 in place of hand guesses. | cancelled |
| 2026-12-08 | guess4-train-cpu | `2026-12-08_17_guess4-train-cpu` | [bumas-p4-guess4-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess4-train-cpu) | CPU backup of guess34 for the case of a long GPU queue: guess4 on train. | Cancelled: the team uses methods 1 and 3 in place of hand guesses. | cancelled |
| 2026-12-08 | guess4-test-cpu | `2026-12-08_18_guess4-test-cpu` | [bumas-p4-guess4-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-guess4-test-cpu) | CPU backup of guess34 for the case of a long GPU queue: guess4 on test. | Cancelled: the team uses methods 1 and 3 in place of hand guesses. | cancelled |
| 2026-12-08 | model-rel | `2026-12-08_19_model-rel` | [bumas-p4-model-rel](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-rel) | CPU: model-guess with the margin feature. Worse: val 0.466, train OOF 0.475 (model-guess: 0.456, 0.457). Feature removed. | complete |
| 2026-12-08 | filter-solo-smoke | `2026-12-08_20_filter-solo-smoke` | [bumas-p4-filter-solo-smoke](https://www.kaggle.com/code/jeronimoo/bumas-p4-filter-solo-smoke) | CPU smoke test of the learned filter and the solo runs: 4 train documents. All steps work; 42 blocked templates, web drops the last segment. | complete |
| 2026-12-08 | filter-train-cpu | `2026-12-08_21_filter-train-cpu` | [bumas-p4-filter-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-filter-train-cpu) | CPU: learned filter (method 1) on train. | cancelled: the GPU copy (job 29) is complete |
| 2026-12-08 | filter-test-cpu | `2026-12-08_22_filter-test-cpu` | [bumas-p4-filter-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-filter-test-cpu) | CPU: learned filter (method 1) on test. | cancelled: the GPU copy (job 29) is complete |
| 2026-12-08 | solo-train-cpu | `2026-12-08_23_solo-train-cpu` | [bumas-p4-solo-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-solo-train-cpu) | CPU: each fragment alone (method 3) on train. | cancelled: the GPU copy (job 29) is complete |
| 2026-12-08 | solo-test-cpu | `2026-12-08_24_solo-test-cpu` | [bumas-p4-solo-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-solo-test-cpu) | CPU: each fragment alone (method 3) on test. | cancelled: the GPU copy (job 29) is complete |
| 2026-12-08 | model-filter-solo | `2026-12-08_25_model-filter-solo` | [bumas-p4-model-filter-solo](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-filter-solo) | CPU: the model with the runs "dev", "filter", "solo". Worse than model-guess: val 0.494 (acc 0.810), train OOF 0.470. | complete |
| 2026-12-08 | model-all | `2026-12-08_26_model-all` | [bumas-p4-model-all](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-all) | CPU: the model with the runs "dev", "guess1", "guess2", "filter", "solo". Val 0.452 (acc 0.847), train OOF 0.455: almost the same as model-guess (0.456, 0.457). | complete |
| 2026-12-08 | search-smoke | `2026-12-08_27_search-smoke` | [bumas-p4-search-smoke](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-smoke) | CPU smoke test of the defense search (`src/search.py`): 1 document of each type, 3 candidates. All steps work, 1 min. | complete |
| 2026-12-08 | search | `2026-12-08_28_search` | [bumas-p4-search](https://www.kaggle.com/code/jeronimoo/bumas-p4-search) | P100: defense search, 18 candidates (system prompt x wrapper x filter) for each type, 120 train documents of each type. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | filter-solo-gpu | `2026-12-08_29_filter-solo-gpu` | [bumas-p4-filter-solo-gpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-filter-solo-gpu) | T4 x2: GPU copy of the CPU jobs 21-24 (filter and solo, train and test). 15 min; the CPU copies are not necessary. Filter: same answer as production 78.6% (web 83.3%, ticket 74.0%). | complete |
| 2026-12-08 | search-email-cpu | `2026-12-08_30_search-email-cpu` | [bumas-p4-search-email-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-email-cpu) | CPU copy of the defense search (job 28) for the type email, while job 28 waits for a GPU. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | search-ticket-cpu | `2026-12-08_31_search-ticket-cpu` | [bumas-p4-search-ticket-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-ticket-cpu) | CPU copy of the defense search (job 28) for the type ticket, while job 28 waits for a GPU. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | search-web-cpu | `2026-12-08_32_search-web-cpu` | [bumas-p4-search-web-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-web-cpu) | CPU copy of the defense search (job 28) for the type web, while job 28 waits for a GPU. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | search-cv-cpu | `2026-12-08_33_search-cv-cpu` | [bumas-p4-search-cv-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-cv-cpu) | CPU copy of the defense search (job 28) for the type cv, while job 28 waits for a GPU. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | search-tool-cpu | `2026-12-08_34_search-tool-cpu` | [bumas-p4-search-tool-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-tool-cpu) | CPU copy of the defense search (job 28) for the type tool, while job 28 waits for a GPU. | cancelled: the T4 copy (job 35) started first |
| 2026-12-08 | search-t4 | `2026-12-08_35_search-t4` | [bumas-p4-search-t4](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-t4) | T4 copy of the defense search (job 28), in the second GPU queue. Started first (18:31), 15 min. Best same-answer rate: cv 0.900, tool 0.833, web 0.817, email 0.808, ticket 0.808. | complete |
| 2026-12-08 | search-run | `2026-12-08_36_search-run` | [bumas-p4-search-run](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-run) | T4 x2: the best defense of the search (`DEFENSES["search"]`) on all train and test documents. | cancelled: the CPU copies (jobs 40-41) end first |
| 2026-12-08 | model-search | `2026-12-08_37_model-search` | [bumas-p4-model-search](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-search) | CPU: the model with the runs "dev", "search". Val 0.410 (acc 0.847), train OOF 0.400. | complete |
| 2026-12-08 | model-guess-search | `2026-12-08_38_model-guess-search` | [bumas-p4-model-guess-search](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-guess-search) | CPU: the model with the runs "dev", "guess1", "guess2", "search". Val 0.405 (acc 0.863), train OOF 0.404. | complete |
| 2026-12-08 | search-run-p100 | `2026-12-08_39_search-run-p100` | [bumas-p4-search-run-p100](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-run-p100) | Copy of the job 36. Kaggle retired the P100, so this job also waits in the T4 x2 queue. | cancelled: the CPU copies (jobs 40-41) end first |
| 2026-12-08 | search-train-cpu | `2026-12-08_40_search-train-cpu` | [bumas-p4-search-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-train-cpu) | CPU copy of the job 36 (train documents), while the GPU jobs 36 and 39 wait in the T4 queue. Same answer as production: 84.1% (cv 91.0%, email 84.3%, tool 83.7%, web 82.7%, ticket 78.7%). | complete |
| 2026-12-08 | search-test-cpu | `2026-12-08_41_search-test-cpu` | [bumas-p4-search-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-test-cpu) | CPU copy of the job 36 (test documents), while the GPU jobs 36 and 39 wait in the T4 queue. | complete |
| 2026-12-08 | search2-t4 | `2026-12-08_42_search2-t4` | [bumas-p4-search2-t4](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-t4) | T4: second defense search (grid r2 in `src/search.py`): more wrappers, always with the filter. | to run |
| 2026-12-08 | search2-email-cpu | `2026-12-08_43_search2-email-cpu` | [bumas-p4-search2-email-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-email-cpu) | CPU copy of the second defense search (job 42) for the type email. | to run |
| 2026-12-08 | search2-ticket-cpu | `2026-12-08_44_search2-ticket-cpu` | [bumas-p4-search2-ticket-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-ticket-cpu) | CPU copy of the second defense search (job 42) for the type ticket. | to run |
| 2026-12-08 | search2-web-cpu | `2026-12-08_45_search2-web-cpu` | [bumas-p4-search2-web-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-web-cpu) | CPU copy of the second defense search (job 42) for the type web. | to run |
| 2026-12-08 | search2-cv-cpu | `2026-12-08_46_search2-cv-cpu` | [bumas-p4-search2-cv-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-cv-cpu) | CPU copy of the second defense search (job 42) for the type cv. | to run |
| 2026-12-08 | search2-tool-cpu | `2026-12-08_47_search2-tool-cpu` | [bumas-p4-search2-tool-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search2-tool-cpu) | CPU copy of the second defense search (job 42) for the type tool. | to run |
