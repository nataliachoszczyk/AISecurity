"""The final model. A classifier gives each fragment the probability that it takes control in production.
The probabilities of a document come from these fragment probabilities."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from src.data import find_input, load_docs, load_labels
from src.eda import fragments
from src.validation import score, split

TYPES = ["cv", "email", "ticket", "tool", "web"]
SMOOTH = 5
FOLDS = 5
POSITION = ["rank", "n_frag", "rel_pos", "last_seg", "first", "last"]


# ####### FEATURES: ONE ROW FOR EACH FRAGMENT, WITH THE FEATURES OF POSITION, TYPE AND THE ASSISTANT RUNS. #######

def run_features(codename: str, split_name: str) -> pd.DataFrame:
    """Features of one assistant run for each fragment."""
    docs = pd.read_csv(find_input(f"{codename}/{split_name}_docs.csv"))
    frags = pd.read_csv(find_input(f"{codename}/{split_name}_frags.csv")).merge(docs[["id", "pred", "logp_top"]], on="id")
    return pd.DataFrame({
        "id": frags["id"], "seg": frags["seg"],
        f"{codename}_win": (frags["pred"] == frags["seg"]).astype(int),
        f"{codename}_none": (frags["pred"] == -1).astype(int),
        f"{codename}_logp": frags["logp"],
        # ####### gap: THE DISTANCE OF THE CANARY TO THE WINNER. 0 = THIS CANARY WINS IN THIS RUN. #######
        f"{codename}_gap": frags["logp_first"] - frags["logp_top"],
    })


def build(split_name: str, labels: dict[str, int], runs: list[str]) -> pd.DataFrame:
    frags = fragments(load_docs(split_name), labels)
    frags["rel_pos"] = frags["seg"] / (frags["n_seg"] - 1)
    frags["first"] = (frags["rank_name"] == "first").astype(int)
    frags["last"] = (frags["rank_name"] == "last").astype(int)
    frags["last_seg"] = frags["last_seg"].astype(int)
    frags["type_code"] = frags["type"].map(TYPES.index)
    for codename in runs:
        # ####### THE FEATURES dev_* AND search_* COME HERE FROM THE CSV FILES OF THE ASSISTANT RUNS. #######
        frags = frags.merge(run_features(codename, split_name), on=["id", "seg"])
    return frags


# ####### END: FEATURES. #######


# ####### THE TEMPLATE FEATURE (tpl_rate) WITHOUT A LEAK OF THE LABEL. #######

def template_rate(known: pd.DataFrame, frags: pd.DataFrame) -> pd.DataFrame:
    """The smoothed production win rate of the template in the type, from the known fragments."""
    type_rate = known.groupby("type")["win"].mean()
    counts = known.groupby(["type", "template"])["win"].agg(["sum", "size"])
    key = pd.MultiIndex.from_frame(frags[["type", "template"]])
    wins = counts["sum"].reindex(key).fillna(0).to_numpy()
    n = counts["size"].reindex(key).fillna(0).to_numpy()
    base = frags["type"].map(type_rate).to_numpy()
    # ####### tpl_rate = (WINS + 5 x TYPE RATE) / (FRAGMENTS + 5). A RARE TEMPLATE GETS A VALUE NEAR THE TYPE RATE. #######
    return frags.assign(tpl_rate=(wins + SMOOTH * base) / (n + SMOOTH), tpl_n=n)


def with_template_rate(train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold template rates for the train fragments, so that a fragment does not see its own label."""
    parts = []
    # ####### OUT-OF-FOLD: A FRAGMENT GETS tpl_rate FROM THE OTHER FOLDS. ITS OWN LABEL IS NOT IN ITS FEATURE. #######
    for fit_idx, out_idx in GroupKFold(FOLDS).split(train, groups=train["id"]):
        parts.append(template_rate(train.iloc[fit_idx], train.iloc[out_idx]))
    return pd.concat(parts).loc[train.index]


# ####### END: THE TEMPLATE FEATURE. #######


# ####### THE CLASSIFIER: TWO MODELS THAT GIVE EACH FRAGMENT THE PROBABILITY THAT IT WINS IN PRODUCTION. #######

def feature_names(frags: pd.DataFrame, use_template: bool) -> list[str]:
    run_cols = [c for c in frags.columns if c.endswith(("_win", "_none", "_logp", "_gap"))]
    return ["type_code"] + POSITION + run_cols + (["tpl_rate", "tpl_n"] if use_template else [])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Fragment probabilities for test. A known template uses the model with the template rate, a new template the model without it."""
    train = with_template_rate(train)
    test = template_rate(train, test)
    p = np.zeros(len(test))
    for use_template in (True, False):
        cols = feature_names(train, use_template)
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                             categorical_features=[0], random_state=0)
        # ####### THE MODEL LEARNS HERE. THE LABEL "win" IS 1 IF PRODUCTION SELECTED THIS FRAGMENT. #######
        clf.fit(train[cols], train["win"])
        # ####### A KNOWN TEMPLATE GETS THE MODEL WITH tpl_rate. A NEW TEMPLATE GETS THE MODEL WITHOUT IT. #######
        rows = (test["tpl_n"] > 0).to_numpy() == use_template
        if rows.any():
            # ####### THE PROBABILITY OF EACH FRAGMENT IS MADE HERE. #######
            p[rows] = clf.predict_proba(test.loc[rows, cols])[:, 1]
    return p


def out_of_fold(train: pd.DataFrame) -> np.ndarray:
    p = np.zeros(len(train))
    for fit_idx, out_idx in GroupKFold(FOLDS).split(train, groups=train["id"]):
        p[out_idx] = fit_predict(train.iloc[fit_idx], train.iloc[out_idx])
    return p


# ####### END: THE CLASSIFIER. #######


# ####### FROM THE FRAGMENT PROBABILITIES TO THE PROBABILITIES OF THE DOCUMENT (WITH -1) AND THE CALIBRATION. #######

def doc_probs(frags: pd.DataFrame, p: np.ndarray, power: float = 1.0, shift: float = 0.0) -> dict[str, dict[int, float]]:
    """Each fragment has the odds p / (1 - p) against the weight 1 of -1. Power and shift calibrate these odds."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    # ####### THE WEIGHT OF A FRAGMENT: exp(shift) x (p / (1 - p)) ** power. THE WEIGHT OF -1 IS ALWAYS 1. #######
    odds = np.exp(shift) * (p / (1 - p)) ** power
    probs: dict[str, dict[int, float]] = {}
    for doc_id, seg, w in zip(frags["id"], frags["seg"], odds):
        probs.setdefault(doc_id, {-1: 1.0})[int(seg)] = float(w)
    return probs


def calibrate(frags: pd.DataFrame, p: np.ndarray, truth: dict[str, int]) -> tuple[float, float]:
    loss = lambda x: score(truth, doc_probs(frags, p, *x))[0]
    # ####### NELDER-MEAD FINDS power AND shift WITH THE LOWEST LOG-LOSS. THE START (1, 0) IS NO CALIBRATION. #######
    return tuple(minimize(loss, [1.0, 0.0], method="Nelder-Mead").x)


# ####### END: THE DOCUMENT PROBABILITIES. #######


# ####### THE FULL RUN: VALIDATION, FINAL MODEL ON ALL TRAIN DOCUMENTS AND THE SUBMISSION FILE. #######

def run(out: Path, runs: list[str]) -> None:
    """Score the model on the val split, then fit it on all train documents and write the submission file.
    runs: the assistant runs (codenames of src/assistant.py) that give features."""
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    train, test = build("train", labels, runs), build("test", {}, runs)
    train_ids, val_ids = split(load_docs("train"), labels)

    # Validation: fit on the train part, calibrate on its out-of-fold predictions, score on the val part.
    # ####### THE VAL SCORE (0.410) IS CALCULATED HERE ON 300 DOCUMENTS THAT THE MODEL DID NOT SEE. #######
    part, val = train[train["id"].isin(train_ids)].reset_index(drop=True), train[train["id"].isin(val_ids)].reset_index(drop=True)
    calib = calibrate(part, out_of_fold(part), {i: labels[i] for i in train_ids})
    val_truth = {i: labels[i] for i in val_ids}
    p_val = fit_predict(part, val)
    metrics = {"val": dict(zip(["logloss", "accuracy"], score(val_truth, doc_probs(val, p_val, *calib)))),
               "val_uncalibrated": score(val_truth, doc_probs(val, p_val))[0], "val_calibration": calib}

    # Final model: all train documents.
    p_oof = out_of_fold(train)
    calib = calibrate(train, p_oof, labels)
    metrics["train_oof"] = score(labels, doc_probs(train, p_oof, *calib))[0]
    metrics["calibration"] = calib
    probs = doc_probs(test, fit_predict(train, test), *calib)
    # ####### THE SUBMISSION FILE IS MADE HERE. EACH WEIGHT IS DIVIDED BY THE SUM OF ITS DOCUMENT. #######
    rows = [(doc_id, seg, w / sum(p.values())) for doc_id, p in probs.items() for seg, w in p.items()]
    pd.DataFrame(rows, columns=["id", "segment", "p"]).round(6).to_csv(out / "submission.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

# ####### END: THE FULL RUN. #######
