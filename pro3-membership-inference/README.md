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

A model usually knows its training data better than other data: it gives the tokens a higher probability. But some texts are easy also without training. Thus we compare BUMAS-mini with reference models that surely did not see the record. Each reference removes one more part of the gain that is not memorization.

![Method](assets/method.png)

*The path of one record from the input to the score. Each group gives features to the regression. The strips show the real per-token values of one known member and one known non-member forum post: one cell for each token. In groups 2-4, blue means that BUMAS-mini gives the token a higher log p than the reference, and orange a lower log p.*

### Per-token values

BUMAS-mini and Qwen3-0.6B-Base read all 10,000 records in the format of the training. For each token, we keep its log probability (log p), and the mean (mu) and the standard deviation (sigma) of log p over the vocabulary. A long text goes in windows of 2,048 tokens with a step of 1,024. A photo record gets six passes over the tokens of its caption:

| Pass | Input |
|---|---|
| O | BUMAS-mini with the own photo, as in S3 |
| S | BUMAS-mini with the photo of a different record of the same source type |
| N02, N10 | BUMAS-mini with noise on the own photo (standard deviation 0.02 or 0.10) |
| C | the LLM of BUMAS-mini, with the caption as plain text |
| Q | Qwen3-0.6B-Base, with the caption as plain text |

The reference models of groups 3 and 4 also read only the caption as plain text. Thus their photo features come two times: for pass C and for pass O.

### 1. BUMAS-mini alone

These features use no reference model. They come from the literature of the task:

- **LOSS** (`loss`): the mean log p.
- **zlib** (`zlib`): the sum of log p, divided by the number of bytes of the text after zlib compression.
- **Min-K%** (`mink20`): the mean log p of the 20% of the tokens with the lowest log p.
- **Min-K%++** (`minkpp20`): the same on z = (log p - mu) / sigma. The value z compares the true token with the tokens that the model expected at this position.

Photos use `loss` and `minkpp20` of pass O. They also use the differences between the passes:

- `img_gain` and `img_gain_top20` (O - S): does the own photo help more than a different photo?
- `img_vs_txt` (O - C): how much does the photo help?
- `noise02_drop`, `noise10_drop`, `noise02_kl` and `noise10_kl`: the drop of log p and the KL divergence from the noise on the photo (O against N02 and N10).

These features do not know if a text is easy. For forum posts, `loss` alone finds 0.15 of the members.

### 2. Gain over Qwen3-0.6B-Base

Qwen3-0.6B-Base is the start point of BUMAS-mini. The gain d = log p(BUMAS-mini) - log p(Qwen) on each token removes the difficulty of the text. Each text gets 7 summaries of d:

- the mean (`ref`) and the median (`ref_median`);
- the ratio of the losses (`ref_ratio`);
- the mean of the 20% largest and of the 20% smallest values (`ref_top20`, `ref_low20`);
- the part of the tokens with d > 0 (`ref_gain_frac`);
- the difference of the Min-K%++ values (`ref_minkpp`).

Photos get 3 features: `ref_img` (O - Q), `ref_txt` and `txt_minkpp` (C - Q).

![Reference](assets/reference.png)

*The loss of each known text for BUMAS-mini and for Qwen. Members (blue) are below the diagonal: BUMAS-mini is less surprised than Qwen. The loss of BUMAS-mini alone (the vertical axis) mixes the two groups.*

For the long texts, this gain is already strong. For forum posts, it is not: BUMAS-mini read many posts of the same forums in S1, so it is better than Qwen also on posts that it did not see. In the method figure, the member post and the non-member post have almost the same mean gain (0.99 and 1.01). For all forum posts, `ref` finds only 0.19 of the members.

### 3. Gain over the domain models

A domain model is Qwen3-0.6B-Base, trained for 2 epochs (all weights) on the known non-members of one fold, all source types together. It knows the style of the domain, but it saw no member. The gain over it removes the knowledge of the style and keeps the memorization. In the method figure, the mean gain is +0.08 for the member post and -0.13 for the non-member post. For all forum posts, `dom` finds 0.70 of the members.

There are two domain models: one for fold 0 and one for fold 1 of `make_folds(seed=0)`. Each model scores all records. A known record gets the log p of the model of the other fold, so no model scores a record that it saw. If one model learned all known non-members, their gain would be too low only in known. Then the regression and the validation would use a false signal. A test record gets the mean log p of the two models.

Each text gets 3 features: the mean gain (`dom`), the mean of the 20% smallest gains (`dom_low20`) and the part of the tokens with a positive gain (`dom_gain_frac`). Photos get the same 3 features for pass C and for pass O.

### 4. Shadow models (LiRA)

The two shadow models are Qwen3-0.6B-Base, each trained for 1 epoch (as in S1) on one random half of all 10,000 records, known and test, without labels. Each record is IN for one model and OUT for the other. For each token:

- m = log p(IN) - log p(OUT): how much one time in the training helps the token;
- g = log p(BUMAS-mini) - log p(OUT): how much better BUMAS-mini is than the OUT model.

If BUMAS-mini saw the record, it acts as the IN model, and g goes up with m. If it did not see the record, it acts as the OUT model, and g stays near 0. This is the idea of LiRA (Carlini et al. 2022). If g has a normal distribution with the same variance for IN and OUT, the log likelihood ratio of IN against OUT for one token is m(2g - m) / 2σ².

![LiRA](assets/lira.png)

*Each dot is one token of a known forum post. The black line is the line g = slope · m, fitted through 0. For the member, the slope is 0.41: g goes up with m, as for the IN model. For the non-member, the slope is -0.04: g stays near 0, as for the OUT model. One token has much noise. The mean of many tokens gives the signal.*

Each text gets 6 features:

- the mean of g (`lira_gain`);
- the mean of m(2g - m) (`lira_llr`);
- the mean of g, weighted by the positive values of m (`lira_wgain`);
- the slope and the correlation of g and m (`lira_slope`, `lira_corr`);
- the mean of m (`shadow_m`).

Photos get the 5 LiRA features for pass C and for pass O, and `shadow_m`: 11 features. The OUT model read half of all records, so it also knows the style of the domain. Thus `lira_gain` is the strongest single feature of the texts (0.74 for forum posts).

### Each feature alone

![Features](assets/features.png)

*TPR@5%FPR of each feature alone on the known records. Each reference makes the signal stronger. For forum posts, LOSS gives 0.15, the gain over Qwen 0.19, and the gain over the domain model or the OUT model 0.70-0.74. The LiRA ratio and slope are weak alone, but they help in the regression. For photos, all features are weak (at most 0.40).*

### 5. One logistic regression for each source type

One logistic regression for each source type (`StandardScaler`, then `LogisticRegression(C=1)`) learns the weights of the features on all known records of the type. Texts have 4 + 7 + 3 + 6 = 20 features, photos 9 + 3 + 6 + 11 = 29 features. The output is the log-odds z = b + Σ wᵢxᵢ, where xᵢ are the standardized features. Thus all source types share one scale, and one threshold is correct for all records. The submission contains z of each test record. The score uses no information about the owner.

![Weights](assets/weights.png)

*The 10 largest weights of each regression, coloured by the group of the feature. The features are standardized, so the weights can be compared. Some features are strongly correlated (for example `dom` and `lira_gain`). Thus a negative weight often only corrects a correlated feature. For the texts, the gains over the domain models and over the OUT model have the largest weights. For the web photos, all weights are small.*

## Evaluation

We use `known.jsonl` for the validation (`src/validation.py`). Each set owner has records in known and in test. Thus we split the records inside each owner, so that each fold sees each owner. The split keeps the member rate. We use 2 folds and 5 seeds, and the metric of the server on all records of one fold together.

## Results

The figures and the table below show the final results of attacks-v8a. First, the score of each known record from the validation. Then, the validation of each source type and the leaderboard score.

![Scores](assets/scores.png)

*The score of each known record from a regression that did not learn on it (2 folds, seed 0). The dashed line is one threshold for all records: 5% of all non-members are above it. For the long texts, the two groups are almost separate. For the web photos, they are on top of each other.*

![Results](assets/results.png)

*Left: the validation of each source type. Right: the score against the length of the records. A long record has many tokens, and each token gives a small proof.*

| Method | CV all | Forum post | Web photo | Writer | Research group | Podcast | Photographer | Leaderboard (public) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Final: attacks-v8a** | **0.631** | 0.843 | 0.111 | 0.919 | 0.997 | 1.000 | 0.503 | **0.774** |

The leaderboard score is higher than "CV all", because test has more records of the sets (57%) than known (41%). The attack finds almost all members of the long texts. The web photos are the weak point: a caption of approximately 24 tokens, seen one time, leaves almost no trace.
