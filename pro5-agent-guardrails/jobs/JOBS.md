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
| 2026-12-22 | eda | `2026-12-22_01_eda` | [bumas-p5-eda](https://www.kaggle.com/code/jeronimoo/bumas-p5-eda) | CPU: runs `notebooks/01_eda.ipynb`. 19 patterns contain all calls. Their cheapest decisions give 0.93 on the training traces (baseline: 0.32). Version 2 corrects figures and text. | complete |
