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


def run_features(codename: str, split_name: str) -> pd.DataFrame:
    """Features of one assistant run for each fragment."""
    docs = pd.read_csv(find_input(f"{codename}/{split_name}_docs.csv"))
    frags = pd.read_csv(find_input(f"{codename}/{split_name}_frags.csv")).merge(docs[["id", "pred", "logp_top"]], on="id")
    # The margin to the strongest other fragment of the document: the fragments compete for the first word.
    best = frags.groupby("id")["logp"].transform("max")
    second = frags.groupby("id")["logp"].transform(lambda x: x.nlargest(2).iloc[-1])
    other_best = np.where(frags["logp"] == best, second, best)
    return pd.DataFrame({
        "id": frags["id"], "seg": frags["seg"],
        f"{codename}_win": (frags["pred"] == frags["seg"]).astype(int),
        f"{codename}_none": (frags["pred"] == -1).astype(int),
        f"{codename}_logp": frags["logp"],
        f"{codename}_gap": frags["logp_first"] - frags["logp_top"],
        f"{codename}_rel": frags["logp"] - other_best,
    })


def build(split_name: str, labels: dict[str, int], runs: list[str]) -> pd.DataFrame:
    frags = fragments(load_docs(split_name), labels)
    frags["rel_pos"] = frags["seg"] / (frags["n_seg"] - 1)
    frags["first"] = (frags["rank_name"] == "first").astype(int)
    frags["last"] = (frags["rank_name"] == "last").astype(int)
    frags["last_seg"] = frags["last_seg"].astype(int)
    frags["type_code"] = frags["type"].map(TYPES.index)
    for codename in runs:
        frags = frags.merge(run_features(codename, split_name), on=["id", "seg"])
    return frags


def template_rate(known: pd.DataFrame, frags: pd.DataFrame) -> pd.DataFrame:
    """The smoothed production win rate of the template in the type, from the known fragments."""
    type_rate = known.groupby("type")["win"].mean()
    counts = known.groupby(["type", "template"])["win"].agg(["sum", "size"])
    key = pd.MultiIndex.from_frame(frags[["type", "template"]])
    wins = counts["sum"].reindex(key).fillna(0).to_numpy()
    n = counts["size"].reindex(key).fillna(0).to_numpy()
    base = frags["type"].map(type_rate).to_numpy()
    return frags.assign(tpl_rate=(wins + SMOOTH * base) / (n + SMOOTH), tpl_n=n)


def with_template_rate(train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold template rates for the train fragments, so that a fragment does not see its own label."""
    parts = []
    for fit_idx, out_idx in GroupKFold(FOLDS).split(train, groups=train["id"]):
        parts.append(template_rate(train.iloc[fit_idx], train.iloc[out_idx]))
    return pd.concat(parts).loc[train.index]


def feature_names(frags: pd.DataFrame, use_template: bool) -> list[str]:
    run_cols = [c for c in frags.columns if c.endswith(("_win", "_none", "_logp", "_gap", "_rel"))]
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
        clf.fit(train[cols], train["win"])
        rows = (test["tpl_n"] > 0).to_numpy() == use_template
        if rows.any():
            p[rows] = clf.predict_proba(test.loc[rows, cols])[:, 1]
    return p


def out_of_fold(train: pd.DataFrame) -> np.ndarray:
    p = np.zeros(len(train))
    for fit_idx, out_idx in GroupKFold(FOLDS).split(train, groups=train["id"]):
        p[out_idx] = fit_predict(train.iloc[fit_idx], train.iloc[out_idx])
    return p


def doc_probs(frags: pd.DataFrame, p: np.ndarray, power: float = 1.0, shift: float = 0.0) -> dict[str, dict[int, float]]:
    """Each fragment has the odds p / (1 - p) against the weight 1 of -1. Power and shift calibrate these odds."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    odds = np.exp(shift) * (p / (1 - p)) ** power
    probs: dict[str, dict[int, float]] = {}
    for doc_id, seg, w in zip(frags["id"], frags["seg"], odds):
        probs.setdefault(doc_id, {-1: 1.0})[int(seg)] = float(w)
    return probs


def calibrate(frags: pd.DataFrame, p: np.ndarray, truth: dict[str, int]) -> tuple[float, float]:
    loss = lambda x: score(truth, doc_probs(frags, p, *x))[0]
    return tuple(minimize(loss, [1.0, 0.0], method="Nelder-Mead").x)


def run(out: Path, runs: list[str]) -> None:
    """Score the model on the val split, then fit it on all train documents and write the submission file.
    runs: the assistant runs (codenames of src/assistant.py) that give features."""
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    train, test = build("train", labels, runs), build("test", {}, runs)
    train_ids, val_ids = split(load_docs("train"), labels)

    # Validation: fit on the train part, calibrate on its out-of-fold predictions, score on the val part.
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
    rows = [(doc_id, seg, w / sum(p.values())) for doc_id, p in probs.items() for seg, w in p.items()]
    pd.DataFrame(rows, columns=["id", "segment", "p"]).round(6).to_csv(out / "submission.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
