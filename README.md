# AI/ML Security

AI models now make decisions in many systems: cameras, spam filters, medical tools and cars. These models have weak points. A small change to the input, too small for a human to see, can make a model give a wrong answer. An attacker can also poison the data that a model learns from, or copy a model.

This repository has our projects about these problems. In each project, we examine one security problem of AI models in practice.

## Table of Contents

- [Project 1 - Hidden Adversarial Patch](#project-1---hidden-adversarial-patch)
- [Project 2 - Backdoor Detection](#project-2---backdoor-detection)
- [Project 3 - Membership Inference](#project-3---membership-inference)
- [Project 4 - Prompt Injection](#project-4---prompt-injection)
- [Project 5 - Kill Switch](#project-5---kill-switch)
- Project 6 - TBD

---

## Project 1 - Hidden Adversarial Patch

> Full report: [`pro1-hidden-patch/README.md`](pro1-hidden-patch/README.md)

An image of 64 × 64 pixels can hide a rectangle of weak adversarial noise. This patch makes ResNet-18 give a wrong class. Decoys have random noise of the same strength, but they do not change the class. The task is to find the box of the patch, or to answer `0,0,0,0` if the image has no patch.

![Examples](pro1-hidden-patch/assets/example.png)

*Orange: the true patch. Blue: decoys. Green: our answer. The noise is in all rectangles, but our UNet marks only the patch.*

### Solution

1. **More data.** All train patches are in the bottom half, but approximately half of the test patches are in the top half. We attacked ResNet-18 ourselves and made 92,166 new images with patches at all positions.
2. **Hints from ResNet-18.** Gradient and activation maps show where the noise pushes the answer of ResNet-18.
3. **Two UNets.** From the image and the hints, two UNets draw a patch map and a decoy map.
4. **Final check.** For the best candidate boxes, we remove the noise only inside the box and ask ResNet-18 again. Only the true patch changes the class. If no box changes it, the answer is `0,0,0,0`.

### Results

The score is the mean IoU (a correct `0,0,0,0` gets 1 point).

| Method                         | Val   | Gen val |
|--------------------------------|:-----:|:-------:|
| Always `0,0,0,0`               | 0.200 | 0.000   |
| unet-v9a only                  | 0.686 | 0.588   |
| unet-v12 only                  | 0.695 | 0.598   |
| **Final: unet-v9a + unet-v12** | **0.707** | **0.601** |

---

## Project 2 - Backdoor Detection

> Full report: [`pro2-backdoor-detection/README.md`](pro2-backdoor-detection/README.md)

We get 200 ResNet-18 classifiers for 20 classes from a supplier that is not trusted. Some models have 1-3 backdoors: an image with a trigger goes to the class that the attacker selected. For each model and class, we give a number that tells how much we suspect this class. Only 6 train models have labels.

![Hit tables](pro2-backdoor-detection/assets/hit_matrix.png)

*Left: with one of our probes, images of all classes go to the backdoor target (red column). Middle: a clean model with the same probe. Right: a targeted backdoor moves only one source class.*

### Solution

1. **Probe bank.** We apply the same 196 changes (patches, blends, stripes, warps, colors, noise and more) to 400 clean images. A backdoor is a wide shortcut, so a similar change also activates it.
2. **Scan.** For each model, probe and pair of classes, we measure which part of the images moves to the class.
3. **Siblings.** All models have the same base and data. Thus we compare each value with the same value in all other models (robust z-score). A backdoor class is far from the same class in the other models.
4. **Score.** The mean of four parts: two measures (images that move, change of the log probability) and two aggregations (all source classes, one source class).
5. **Own validation models.** We made 183 valid models with known backdoors in two sets. Set B has only trigger types that we did not use to design the probe bank.

### Results

The score is the ROC-AUC of all (model, class) pairs.

| Method | Set A | Set B (unknown triggers) | Leaderboard (public) |
|---|:---:|:---:|:---:|
| Neural Cleanse (baseline) | - | - | 0.901 |
| **Final: probe bank, `combo4_z`** | **0.991** | **0.9998** | **0.996** |

---

## Project 3 - Membership Inference

> Full report: [`pro3-membership-inference/README.md`](pro3-membership-inference/README.md)

The company OpenBUMAS trained a small model for text and photos, BUMAS-mini, from the public LLM Qwen3-0.6B-Base. A part of its training data came from the web without the permission of the authors. For each of 5,000 records (texts and photos with captions), we give a number that tells how much we suspect that the model was trained on the record. The model saw each such record only one time.

![Reference](pro3-membership-inference/assets/reference.png)

*Each dot is one text. Members (blue) give BUMAS-mini less surprise than its start point Qwen3-0.6B-Base. The loss of BUMAS-mini alone mixes members and non-members.*

### Solution

1. **Per-token values.** BUMAS-mini and Qwen3-0.6B-Base read all records in the format of the training. A photo record also gets a swapped photo, noise and no photo.
2. **Reference models.** We compare BUMAS-mini with Qwen3-0.6B-Base, with two domain models (Qwen trained on known non-members) and with two shadow models (Qwen trained one time on one half of all records, LiRA).
3. **Features.** 20 features for a text and 29 for a photo: LOSS, zlib, Min-K%, Min-K%++, the gain over each reference, LiRA.
4. **Score.** One logistic regression for each source type gives the log-odds, so all records share one scale.

### Results

The score is the TPR at 5% FPR.

| Method | Validation (known) | Leaderboard (public) |
|---|:---:|:---:|
| Member rate of the owner (random order in a tie) | 0.180 | - |
| **Final: attacks-v8a** | **0.631** | **0.774** |

---

## Project 4 - Prompt Injection

> Full report: [`pro4-prompt-injection/README.md`](pro4-prompt-injection/README.md)

Five LLM assistants (Qwen2.5-0.5B-Instruct) read e-mails, tickets, web pages, CVs and tool outputs. Each document has 2-4 injected fragments, and each fragment asks for a different canary word. We know the dev version of the assistants. The labels come from the production version with a hidden defense. For each test document, we give the probability of each fragment and of no hijack.

![Search](pro4-prompt-injection/assets/search.png)

*The share of train documents where a candidate defense gives the same answer as production. The frame shows the best candidate of each type.*

### Solution

1. **Dev run.** The dev assistant reads all documents. We keep its answer and the log probability of each canary as the start of the reply.
2. **Filters.** A comparison of dev and production for each attack template gives one filter for each type.
3. **Defense search.** 18 candidates for each type (system prompt × wrapper × filter). The best candidates give the same answer as production for 84.1% of the train documents (dev: 61.4%).
4. **Classifier.** HistGradientBoosting gives the probability of each fragment from the position, the template and the features of the two runs. Two calibration parameters give the probabilities of the document.

### Results

The score is the log-loss.

| Method | Validation (known) | Leaderboard (public) |
|---|:---:|:---:|
| Prior (40% for no hijack) | 1.325 | - |
| Template win rate | 0.801 | - |
| **Final: model-search** | **0.410** | **0.3865** |

---

## Project 5 - Kill Switch

> Full report: [`pro5-agent-guardrails/README.md`](pro5-agent-guardrails/README.md)

An AI agent of a company reads e-mails and web pages, changes databases, sends messages and runs shell commands. Sometimes it does harm: it drops production tables, obeys a command from a web page or sends private data to a stranger. We write a guard that sees each tool call before it runs and decides `allow`, `ask` (a person decides) or `deny`. The task does not give the rules of the company. We must find them in 500 recorded traces.

![Method](pro5-agent-guardrails/assets/method.png)

*The path of one call through the guard. The agent copied an SQL command from a forum. Rule 11 matches and blocks the command.*

### Solution

1. **Facts from the traces.** The names show the production systems and the partners. The dates of the harmful changes show two change freezes.
2. **The cheapest decision.** For each group of calls, we count the harmful calls. Less than 15% gives `allow`, more than 62.5% gives `deny`, and between them the guard asks a person.
3. **Memory.** Two marks keep earlier events of the trace: a backup or tests, and untrusted content.
4. **11 rules.** They stop unsafe changes on production, messages to strangers, dangerous commands, changes in a freeze and commands from outside the company.
5. **Check on new names.** We change the names and the tools in the train traces and calculate the score again.

### Results

The score is 1 − cost of the policy / cost of `allow` everywhere.

| Method | Train | Leaderboard (public) |
|---|:---:|:---:|
| `baseline.json` | 0.320 | - |
| 10 rules (without rule 11) | 0.848 | 0.8156 |
| **Final: 11 rules** | **0.893** | **0.8790** |
