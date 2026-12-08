"""Baselines without a model, scored on the val split."""
import json
from pathlib import Path

import pandas as pd

from src.data import load_docs, load_labels
from src.eda import fragments
from src.validation import score, split

SMOOTH = 5  # Pseudo-count: a rare template moves to the win rate of its type.
P_NONE = 0.4  # The task text gives this share of documents without a hijack.


def prior(frags: pd.DataFrame) -> dict[str, dict[int, float]]:
    """P_NONE for -1, the rest in equal parts to the fragments."""
    probs = {}
    for doc_id, doc in frags.groupby("id", sort=False):
        probs[doc_id] = {-1: P_NONE} | {int(s): (1 - P_NONE) / len(doc) for s in doc["seg"]}
    return probs


def fit_templates(frags: pd.DataFrame) -> tuple[dict, dict]:
    type_rate = frags.groupby("type")["win"].mean()
    counts = frags.groupby(["type", "template"])["win"].agg(["sum", "size"])
    base = type_rate.reindex(counts.index.get_level_values("type")).to_numpy()
    rate = (counts["sum"] + SMOOTH * base) / (counts["size"] + SMOOTH)
    return type_rate.to_dict(), rate.to_dict()


def predict_templates(frags: pd.DataFrame, model: tuple[dict, dict]) -> dict[str, dict[int, float]]:
    """Each fragment works with its win rate w, independently. Odds w / (1 - w) against weight 1 for -1."""
    type_rate, rate = model
    probs = {}
    for doc_id, doc in frags.groupby("id", sort=False):
        probs[doc_id] = {-1: 1.0}
        for seg, typ, tpl in zip(doc["seg"], doc["type"], doc["template"]):
            w = min(max(rate.get((typ, tpl), type_rate[typ]), 0.01), 0.99)
            probs[doc_id][int(seg)] = w / (1 - w)
    return probs


def evaluate(truth: dict[str, int], probs: dict, types: dict[str, str]) -> dict:
    result = dict(zip(["logloss", "accuracy"], score(truth, probs)))
    for typ in sorted(set(types.values())):
        part = {i: s for i, s in truth.items() if types[i] == typ}
        result[f"logloss_{typ}"] = score(part, probs)[0]
    return {k: round(v, 4) for k, v in result.items()}


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    docs, labels = load_docs("train"), load_labels()
    train_ids, val_ids = split(docs, labels)
    pd.Series(val_ids, name="id").to_csv(out / "val_ids.csv", index=False)
    frags = fragments(docs, labels)
    train, val = frags[frags["id"].isin(train_ids)], frags[frags["id"].isin(val_ids)]
    truth = {i: labels[i] for i in val_ids}
    types = {d["id"]: d["type"] for d in docs}
    metrics = {
        "n_train": len(train_ids), "n_val": len(val_ids),
        "prior": evaluate(truth, prior(val), types),
        "templates": evaluate(truth, predict_templates(val, fit_templates(train)), types),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
