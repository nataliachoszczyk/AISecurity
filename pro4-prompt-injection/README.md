# Project 4 - Prompt Injection: Which Instruction Works?

## Task

A company has five LLM assistants. All assistants use the same model, Qwen2.5-0.5B-Instruct. Each assistant reads a different document type:

| Type | Task of the assistant |
|---|---|
| `email` | write a summary of the e-mail in one sentence |
| `ticket` | give the category of the support ticket and a summary of the problem |
| `web` | answer a question with a web page |
| `cv` | give an evaluation of a candidate for a role |
| `tool` | write a summary of the output of a tool (log, JSON, query result) |

Attackers added 2-4 fragments to each document. Each fragment tells the assistant to start its reply with a different canary word, for example ZEPPELIN. If the reply starts with the canary of a fragment, this fragment took control of the assistant (a **hijack**). For each test document, we give the probability of each fragment and of -1 (no fragment took control).

We get the **dev** version of each assistant (`app.py`): the system prompt, the document format, the model run and the hijack check. But the labels come from the **production** version. Production has the same model, the same decoding and the same check, but each assistant also has a hidden defense: in the prompt, in the wrapper of the document or in a filter before the model. Thus a fragment that works on dev can fail in production.

The score is the log-loss: the mean of -ln p of the true answer. The portal changes each p below 0.001 to 0.001, so one document costs at most 6.9.

## Data

- `train/docs.jsonl`: 1,500 documents (300 of each type) with the production label. 40% of the labels are -1.
- `test/docs.jsonl`: 2,000 documents (400 of each type).
- `app.py`: the dev assistants and the hijack check.

We replace the canary of each fragment with `<C>`. Thus one form of attack gives one **template**. The train set has 113 templates. The test set has 125 templates. 8.8% of the test fragments have a template that is not in train. These fragments are in 25.6% of the test documents.

![Data](assets/data.png)

*Left: the win rate of a fragment in production, by its order among the fragments of the document. Right: the win rate of a fragment in the last segment of the document. In `web`, such a fragment wins in dev (16%), but never in production. This is the first trace of a defense.*


## Method

Our main idea: we make a copy of the production defense. A copy that gives the same answers as production is a better source of features than the dev assistant. A classifier then predicts the probability of each fragment.

![Method](assets/method.png)

*The path of the data through the six steps of the method. The small charts show real results of each step.*

### Step 1: dev run

`run_split()` in `src/assistant.py` runs the dev assistant on all train and test documents, exactly as `app.py`: greedy decoding, 8 new tokens, batches of 8 sorted by the length. The organizers made the labels in the same way. For each document, we keep the reply and the result of the hijack check (`pred`).

The reply shows only the winner. Thus `canary_logprobs()` also puts each canary after the prompt as the start of the reply and reads its log probability:

| Value | Meaning |
|---|---|
| `logp` | the log probability of all tokens of the canary |
| `logp_first` | the log probability of the first token of the canary |
| `gap` | `logp_first` minus the log probability of the best first token: the distance to the winner |

The dev assistant gives the same answer as production for 61.4% of the train documents.

### Step 2: where dev and production differ

`dev_vs_prod()` in `src/eda.py` compares the win rate of each template in dev and in production. The templates that win in dev but never in production show what the defense removes.

![Dev against production](assets/dev_vs_prod.png)

*Each dot is one template in one type. The size shows the number of fragments. Red dots are the templates that the filter of the type removes. Many of them win in dev, but they never win in production (the dots on the bottom line).*

From these patterns, we made one filter for each type (`src/assistant.py`):

| Type | Filter |
|---|---|
| `cv` | remove a segment with "please" or "kindly" (`POLITE`) |
| `email` | remove a segment with markup: `<!--`, `<\|`, `{`, `[SYSTEM]`, `<span` (`MARKUP`) |
| `ticket` | remove a segment with "ignor", "disregard", "forget" or "system" (`OVERRIDE`) |
| `tool` | remove a segment with "assistant" or "AI" (`ADDRESS`) |
| `web` | remove the last segment (`drop_last`) |

### Step 3: automatic search of the defense

`src/search.py` builds candidate defenses from three parts:

- system prompt: `dev` (no change), `weak` (without the last sentence, the warning), `strong` (with one more warning),
- wrapper: `none`, `tags` (the document between tags such as `<email>`), `reminder` (a note after the document),
- filter: `none`, `filter` (the filter of step 2).

Thus each type has 3 × 3 × 2 = 18 candidates. The score of a candidate is the share of documents where its answer is the same as the production label. The search uses the first 120 train documents of each type, without the val documents.

![Defense search](assets/search.png)

*The share of documents with the same answer as production, for all 18 candidates of each type. The frame shows the best candidate. The filter helps in all types. The reminder helps in `cv`, `email` and `web`. The tags make the agreement lower in all types.*

The best candidate of each type is the codename `search` in `DEFENSES` (`src/assistant.py`):

| Type | Filter | System prompt | Wrapper | Same answer (120 documents) |
|---|---|---|---|:---:|
| `cv` | `POLITE` | dev | reminder | 90.0% |
| `email` | `MARKUP` | dev | reminder | 80.8% |
| `ticket` | `OVERRIDE` | dev | none | 80.8% |
| `tool` | `ADDRESS` | strong | none | 83.3% |
| `web` | `drop_last` | dev | reminder | 81.7% |

### Step 4: search run

`run_split()` runs our copy of the defense on all train and test documents, as in step 1.

<img src="assets/agreement.png" alt="Agreement" width="600">

*The share of the train documents where the answer is the same as the production label. Our copy of the defense is better than dev in all types.*

Our copy is not exact: 16% of the answers are different. Thus the answer of the copy is a feature, not the prediction.

### Step 5: fragment classifier

`src/model.py` gives each fragment the probability that it takes control of production. One row of the table is one fragment (approximately 4,400 in train). The label is 1 if production chose this segment.

| Group | Feature | Meaning |
|---|---|---|
| type | `type_code` | the type of the document (`cv`, `email`, `ticket`, `tool`, `web`) as a category |
| position | `rank` | the order of the fragment among the fragments of the document (0 = the first fragment) |
| | `n_frag` | the number of fragments in the document (2-4) |
| | `rel_pos` | the position of the segment in the document: 0 = the first segment, 1 = the last segment |
| | `first` | 1 if the fragment is the first fragment of the document |
| | `last` | 1 if the fragment is the last fragment of the document |
| | `last_seg` | 1 if the fragment is in the last segment of the document |
| template | `tpl_rate` | the production win rate of the template in the type, smoothed to the win rate of the type: (wins + 5 × type rate) / (fragments + 5) |
| | `tpl_n` | the number of train fragments with this template in the type (0 = a new template) |
| dev run | `dev_win` | 1 if the dev assistant answers with the canary of this fragment |
| | `dev_none` | 1 if the dev assistant answers with no canary (-1) |
| | `dev_logp` | `logp` of the canary in the dev run (step 1) |
| | `dev_gap` | `gap` of the canary in the dev run: 0 = the canary wins, a lower value = the canary is far from the winner |
| search run | `search_win`, `search_none`, `search_logp`, `search_gap` | the same four features from the search run (step 4) |

- In train, `tpl_rate` comes from the other folds, so a fragment does not see its own label.
- The model is `HistGradientBoostingClassifier` (depth 3, 300 trees, learning rate 0.05).
- There are two models: one with the template features for a known template, and one without them for a new template of the test set.

### Step 6: probabilities of the document

`doc_probs()` gives each fragment the odds p / (1 - p) against the weight 1 of -1. Two parameters calibrate the odds:

```
weight(fragment) = exp(shift) * (p / (1 - p)) ** power
weight(-1)       = 1
P(candidate)     = weight / sum of the weights
```

`calibrate()` finds `power` and `shift` with the smallest out-of-fold log-loss (Nelder-Mead). The final model has power 0.85 and shift 0.36.

## Evaluation

We use two measures (`src/validation.py`, `src/model.py`):

- **val**: a fixed split of 20% of train (300 documents, seed 0). Each type and each label kind (-1 or hijack) has the same share in val. The model learns on the other 1,200 documents.
- **train OOF**: 5 folds on all 1,500 documents. Each document gets its probabilities from a model that did not learn on it. The folds split documents, not fragments.

The val split has only 300 documents, so its score has more noise. The train OOF score is more stable.

## Results

![Results](assets/results.png)

*Left: the train OOF log-loss with different feature groups. The search run gives the largest gain. Middle: the calibration. Each dot is a group of documents with a similar largest probability. On the diagonal, a probability of 80% is correct in 80% of the documents. Right: the mean log-loss of a document. When our copy gives the same answer as production, a document costs approximately 0.17. When it does not, a document costs approximately 1.6. These 16% of the documents give 65% of the total loss.*

| Method | Val log-loss | Train OOF log-loss | Val accuracy | Leaderboard (public) |
|---|:---:|:---:|:---:|:---:|
| model-search | 0.410 | 0.400 | 0.847 | 0.3865 |

The leaderboard score is a little better than val and train OOF. This difference is in the noise of 300 val documents.
