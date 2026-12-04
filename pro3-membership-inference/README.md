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

A model usually knows its training data better than other data: it gives the true tokens a higher probability. But some texts are easy also without training. Thus we compare BUMAS-mini with reference models that surely did not see the record. Each step of the method uses a better reference.

![Method](assets/method.png)

*The path of one record. Each step gives the features in its boxes to the regression. The small charts show the three largest weights of each regression.*

Each model reads the record in the format of the training. For each token, the model gives the probability of the true next token. The features are summaries of these values over all tokens of the record. For a photo, BUMAS-mini reads the caption with the own photo, with the photo of a different record, with noise on the photo and without the photo.

The last step is one logistic regression for each source type. Its output is the log-odds, so all source types share one scale, and one threshold is correct for all records. The score uses no information about the owner.

### Features

| Step | Feature | What it measures |
|---|---|---|
| 1 | `loss` | the mean log probability of the true tokens (LOSS) |
| 1 | `zlib` | the sum of the log probabilities, divided by the size of the text after zlib compression |
| 1 | `mink20` | the mean log probability of the 20% least probable tokens (Min-K%) |
| 1 | `minkpp20` | the same, but each token is compared with the other tokens that the model expected (Min-K%++) |
| 1, photo | `img_gain`, `img_gain_top20` | the caption with the own photo against the caption with a different photo |
| 1, photo | `img_vs_txt` | the caption with the photo against the caption without the photo |
| 1, photo | `noise02_drop`, `noise10_drop`, `noise02_kl`, `noise10_kl` | how much the prediction changes with noise on the photo |
| 2 | `ref` | the mean gain over Qwen on each token: log p(BUMAS-mini) - log p(Qwen) |
| 2 | `ref_ratio`, `ref_median`, `ref_top20`, `ref_low20`, `ref_gain_frac`, `ref_minkpp` | other summaries of the same gain: the ratio of the losses, the median, the mean of the 20% largest and smallest gains, the part of the tokens with a gain, the gain of the Min-K%++ values |
| 2, photo | `ref_img`, `ref_txt`, `txt_minkpp` | the gain over Qwen with the photo and without the photo |
| 3 | `dom`, `dom_low20`, `dom_gain_frac` | the mean gain over the domain model, the mean of the 20% smallest gains, the part of the tokens with a gain |
| 4 | `lira_gain` | the mean gain over the OUT shadow model (g) |
| 4 | `lira_llr` | the log likelihood ratio of IN against OUT: the mean of m(2g - m) |
| 4 | `lira_wgain`, `lira_slope`, `lira_corr` | how g follows m: the gain weighted by m, the slope and the correlation |
| 4 | `shadow_m` | the mean of m: how much one time in the training changes the record |

Photos use the features of steps 3 and 4 two times: for the caption without the photo (`_txt_`) and with the photo (`_own_`).

### Why the references help

**Qwen3-0.6B-Base (step 2)** is the start point of BUMAS-mini. The gain over it removes the difficulty of the text.

![Reference](assets/reference.png)

*The loss of each known text for BUMAS-mini and for Qwen. Members (blue) are below the diagonal: BUMAS-mini is less surprised than Qwen. The loss of BUMAS-mini alone (the vertical axis) mixes the two groups.*

**The domain models (step 3).** BUMAS-mini read many texts of the same style in S1. Thus it is better than Qwen also on records that it did not see. A domain model is Qwen, trained for 2 epochs on the known non-members of one fold. It knows the style of the data, but it saw no member. There are two domain models, one for each fold. A known record gets the model of the other fold, and a test record gets the mean of the two models. Thus no model scores a record that it saw.

**The shadow models (step 4)** are two copies of Qwen. Each copy is trained for 1 epoch on one random half of all 10,000 records, so each record is IN for one model and OUT for the other. For each token, m = log p(IN) - log p(OUT) and g = log p(BUMAS-mini) - log p(OUT). If BUMAS-mini saw the record, g goes up with m. If not, g stays near 0. This is the idea of LiRA (Carlini et al. 2022).

![LiRA](assets/lira.png)

*Each dot is one token of a known forum post. The black line is the line g = slope · m, fitted through 0. For the member, the slope is 0.41: g goes up with m, as for the IN model. For the non-member, the slope is -0.04: g stays near 0, as for the OUT model. One token has much noise. The mean of many tokens gives the signal.*

### Each feature alone

![Features](assets/features.png)

*TPR@5%FPR of each feature alone on the known records. Each reference makes the signal stronger. For forum posts, LOSS gives 0.15, the gain over Qwen 0.19, and the gain over the domain model or the OUT model 0.70-0.74. The LiRA ratio and slope are weak alone, but they help in the regression. For photos, all features are weak (at most 0.40).*

## Evaluation

We use `known.jsonl` for the validation (`src/validation.py`). Each set owner has records in known and in test. Thus we split the records inside each owner, so that each fold sees each owner. The split keeps the member rate. We use 2 folds and 5 seeds, and the metric of the server on all records of one fold together.

## Results

The figures and the table below show the final results. First, the score of each known record from the validation. Then, the validation of each source type and the leaderboard score.

![Scores](assets/scores.png)

*The score of each known record from a regression that did not learn on it (2 folds, seed 0). The dashed line is one threshold for all records: 5% of all non-members are above it. For the long texts, the two groups are almost separate. For the web photos, they are on top of each other.*

![Results](assets/results.png)

*Left: the validation of each source type. Right: the score against the length of the records. A long record has many tokens, and each token gives a small proof.*

| Method | CV all | Forum post | Web photo | Writer | Research group | Podcast | Photographer | Leaderboard (public) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Final: attacks-v8a** | **0.631** | 0.843 | 0.111 | 0.919 | 0.997 | 1.000 | 0.503 | **0.774** |

The leaderboard score is higher than "CV all", because test has more records of the sets (57%) than known (41%). The attack finds almost all members of the long texts. The web photos are the weak point: a caption of approximately 24 tokens, seen one time, leaves almost no trace.
