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
| 2026-12-08 | dev | `2026-12-08_04_dev` | [bumas-p4-dev](https://www.kaggle.com/code/jeronimoo/bumas-p4-dev) | Dev assistant on all train and test documents, 9 min. Same answer as production: 61.4% (web 71.3%, ticket 54.0%). | complete |
| 2026-12-08 | dev-vs-prod | `2026-12-08_05_dev-vs-prod` | [bumas-p4-dev-vs-prod](https://www.kaggle.com/code/jeronimoo/bumas-p4-dev-vs-prod) | CPU: win rates of dev and production for each type, template and position. Some templates win in dev but never in production: this shows the defenses. | complete |
| 2026-12-08 | search-t4 | `2026-12-08_35_search-t4` | [bumas-p4-search-t4](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-t4) | T4 copy of the defense search (job 28), in the second GPU queue. Started first (18:31), 15 min. Best same-answer rate: cv 0.900, tool 0.833, web 0.817, email 0.808, ticket 0.808. | complete |
| 2026-12-08 | model-search | `2026-12-08_37_model-search` | [bumas-p4-model-search](https://www.kaggle.com/code/jeronimoo/bumas-p4-model-search) | CPU: the model with the runs "dev", "search". Val 0.410 (acc 0.847), train OOF 0.400. | complete |
| 2026-12-08 | search-train-cpu | `2026-12-08_40_search-train-cpu` | [bumas-p4-search-train-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-train-cpu) | CPU copy of the job 36 (train documents), while the GPU jobs 36 and 39 wait in the T4 queue. Same answer as production: 84.1% (cv 91.0%, email 84.3%, tool 83.7%, web 82.7%, ticket 78.7%). | complete |
| 2026-12-08 | search-test-cpu | `2026-12-08_41_search-test-cpu` | [bumas-p4-search-test-cpu](https://www.kaggle.com/code/jeronimoo/bumas-p4-search-test-cpu) | CPU copy of the job 36 (test documents), while the GPU jobs 36 and 39 wait in the T4 queue. | complete |
| 2026-12-09 | readme-figures | `2026-12-09_01_readme-figures` | [bumas-p4-readme-figures](https://www.kaggle.com/code/jeronimoo/bumas-p4-readme-figures) | CPU: `src/figures.py` draws the figures of the README (method, data, dev against production, defense search, agreement, results). | queued |
