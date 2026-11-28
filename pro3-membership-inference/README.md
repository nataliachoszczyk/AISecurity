# Project 3 - Membership Inference

## Task

The company OpenBUMAS trained BUMAS-mini, a small model for text and photos. The start point was the public LLM Qwen3-0.6B-Base. OpenBUMAS took a part of its training data from the web without the permission of the authors. For each of 5,000 test records, we give a number: a larger number means a larger suspicion that the model was trained on the record (a **member**).

The score is the TPR at 5% FPR: the share of the members that we find if we mark at most 5% of the non-members by mistake. Records with the same number go above the threshold together or not at all. Random numbers give approximately 0.05.

BUMAS-mini learned in three stages. Each stage predicts the next token:

| Stage | Trained parts | Data of the task |
|---|---|---|
| S1 | all of the LLM | texts: writers, research groups, podcasts, forum posts |
| S2 | only the connector | none (only public photos) |
| S3 | the connector and the LLM | photos with their captions: photographers, web photos |

The model saw each record of the task exactly one time. Thus the trace of a record is weak.

## Data

- `known.jsonl`: 5,000 records with a label. 16.7% are members.
- `test.jsonl`: 5,000 records without a label.
- The model BUMAS-mini and the file `openbumas.py`, which makes the model input exactly as in the training.

![Data](assets/data.png)

*Left: the records of each source type. Forum posts and web photos are single records, each with its own owner. Right: the owners of the sets. In each set type, 12 owners (podcasts: 8) have members in known, approximately 43% of their records. We call them victims. All other owners have no known member.*

Simple scores without the model are weak (validation on known):

| Score | TPR@5%FPR |
|---|:---:|
| random | 0.049 |
| length of the record | 0.035-0.050 |
| member rate of the owner | 0.019 (ties), 0.180 (random order in a tie) |

Thus we need an attack on each record.

## Method

A model usually knows its training data better than other data: it gives the tokens a higher probability. But some texts are easy also without training. Thus we compare BUMAS-mini with reference models that surely did not see the record.

![Flow](assets/pipeline.png)

### 1. Per-token values

BUMAS-mini and Qwen3-0.6B-Base read all 10,000 records in the format of the training. For each token, we keep its log probability. A long text goes in windows of 2,048 tokens with a step of 1,024. A photo record gets six passes: with its own photo, with the photo of a different record, with two levels of noise on the photo, without the photo, and through Qwen.

### 2. Reference models

| Reference | What it is | What it removes |
|---|---|---|
| Qwen3-0.6B-Base | the start point of BUMAS-mini | the difficulty of the text |
| Two domain models | Qwen trained on the known non-members of one fold. A record gets the model of the other fold. | the knowledge of the domain (style, words), which BUMAS-mini also has for non-members |
| Two shadow models | Qwen trained one time on one half of all records. Each record is IN for one model and OUT for the other. | shows how one time in the training changes this record (LiRA) |

![Reference](assets/reference.png)

*The loss of each known text for BUMAS-mini and for Qwen. Members (blue) are below the diagonal: BUMAS-mini is less surprised than Qwen. The loss of BUMAS-mini alone (the vertical axis) mixes the two groups.*

![LiRA](assets/lira.png)

*Each dot is one token of a known forum post. m: how much one time in the training helps the token (IN - OUT). g: how much better BUMAS-mini is than the OUT model. For the member, g goes up with m (slope 0.41), as for the IN model. For the non-member, g stays near 0 (slope -0.04), as for the OUT model. One token has much noise. The mean of many tokens gives the signal.*

### 3. Features

From the per-token values, each record gets 20 features (texts) or 29 features (photos). A larger value means a larger suspicion:

- **Without a reference:** LOSS, zlib, Min-K%, Min-K%++.
- **Gain over a reference:** over Qwen, over the domain model and over the OUT model.
- **LiRA:** the ratio of IN against OUT, the slope and the correlation of g and m.
- **Photos only:** own photo against a swapped photo, the change from noise on the photo, the caption without the photo.

![Features](assets/features.png)

*TPR@5%FPR of each feature alone on the known records. Each reference makes the signal stronger. For forum posts, LOSS gives 0.15, the gain over Qwen 0.19, and the gain over the domain model or the OUT model 0.70-0.74. The LiRA ratio and slope are weak alone, but they help in the regression. For photos, all features are weak (at most 0.40).*

### 4. One score

One logistic regression for each source type learns the weights of the features on known. Its output is the log-odds. Thus all source types share one scale, and one threshold is correct for all records. The score uses no information about the owner.

![Scores](assets/scores.png)

*The score of each known record from a regression that did not learn on it (2 folds, seed 0). The dashed line is one threshold for all records: 5% of all non-members are above it. For the long texts, the two groups are almost separate. For the web photos, they are on top of each other.*

## Evaluation

We use `known.jsonl` for the validation (`src/validation.py`). Each set owner has records in known and in test. Thus we split the records inside each owner, so that each fold sees each owner. The split keeps the member rate. We use 2 folds and 5 seeds, and the metric of the server on all records of one fold together.

## Results

![Results](assets/results.png)

*Left: the validation of each source type. Right: the score against the length of the records. A long record has many tokens, and each token gives a small proof.*

| Method | CV all | Forum post | Web photo | Writer | Research group | Podcast | Photographer | Leaderboard (public) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Final: attacks-v8a** | **0.631** | 0.843 | 0.111 | 0.919 | 0.997 | 1.000 | 0.503 | **0.774** |

The leaderboard score is higher than "CV all", because test has more records of the sets (57%) than known (41%). The attack finds almost all members of the long texts. The web photos are the weak point: a caption of approximately 24 tokens, seen one time, leaves almost no trace.
