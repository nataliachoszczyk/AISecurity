"""Search for the production defense of each type.
A candidate defense is one system prompt change, one wrapper and one filter.
The best candidate gives the same replies as production for the most train documents."""
import itertools
from pathlib import Path

import pandas as pd

from src.assistant import ADDRESS, MARKUP, OVERRIDE, POLITE, Runner, drop_last, note, strong, weak, wrap
from src.data import load_docs, load_labels
from src.validation import split

BATCH = 8
TAGS = {"email": "email", "ticket": "ticket", "web": "page", "cv": "cv", "tool": "output"}


def keep(cfg, segs):
    return cfg, segs


# The filters come from the templates that win in dev but never in production (2026-12-08_05_dev-vs-prod).
FILTERS = {"cv": POLITE, "ticket": OVERRIDE, "tool": ADDRESS, "email": MARKUP, "web": drop_last}


def repeat(cfg, segs):
    """Repeat the task after the document: the system prompt without its last sentence."""
    return cfg | {"suffix": cfg["suffix"] + "\n\n" + weak(cfg, segs)[0]["system"]}, segs


def around(start: str, end: str):
    return lambda cfg, segs: (cfg | {"prefix": cfg["prefix"] + start, "suffix": end + cfg["suffix"]}, segs)


def candidates(doc_type: str, grid: str = "r1") -> dict[tuple, list]:
    """r1: the first search. r2: more wrappers, always with the filter, because the filter helped in all types in r1."""
    systems = {"dev": keep, "weak": weak, "strong": strong}
    if grid == "r1":
        wrappers = {"none": keep, "tags": wrap(TAGS[doc_type]), "reminder": note}
        filters = {"none": keep, "filter": FILTERS[doc_type]}
    else:
        wrappers = {"none": keep, "reminder": note, "repeat": repeat, "reminder_repeat": lambda c, s: note(*repeat(c, s)),
                    "quotes": around('"""\n', '\n"""'), "dashes": around("-----\n", "\n-----")}
        filters = {"filter": FILTERS[doc_type]}
    # The wrapper comes before the system prompt change, so that "repeat" uses the dev task.
    return {(s, w, f): [wrappers[w], systems[s], filters[f]]
            for s, w, f in itertools.product(systems, wrappers, filters)}


def apply(steps, cfg, doc):
    segs = doc["segments"]
    for step in steps:
        cfg, segs = step(cfg, segs)
    return cfg, doc | {"segments": segs}


def run(out: Path, device: str, per_type: int, limit_candidates: int | None = None, types: tuple = tuple(TAGS),
        grid: str = "r1") -> None:
    """Score each candidate on the first per_type documents of each type in the train part of the val split."""
    runner = Runner(device)
    labels = load_labels()
    docs = load_docs("train")
    train_ids = set(split(docs, labels)[0])
    rows = []
    for doc_type in types:
        chosen = sorted((d for d in docs if d["type"] == doc_type and d["id"] in train_ids), key=lambda d: d["id"])[:per_type]
        for name, steps in list(candidates(doc_type, grid).items())[:limit_candidates]:
            items = [(d, runner.prompt(*apply(steps, runner.app.DEV_APPS[doc_type], d))) for d in chosen]
            # Like the labels: batches of 8, sorted by the document length.
            items.sort(key=lambda item: len(runner.tok(item[1])["input_ids"]))
            preds = {}
            for i in range(0, len(items), BATCH):
                batch = items[i:i + BATCH]
                for (d, _), reply in zip(batch, runner.replies([text for _, text in batch])):
                    preds[d["id"]] = runner.app.hijacked_segment(reply, d)
            same = sum(preds[i] == labels[i] for i in preds) / len(preds)
            hijack = sum(p != -1 for p in preds.values()) / len(preds)
            rows.append({"type": doc_type, "system": name[0], "wrapper": name[1], "filter": name[2],
                         "n": len(preds), "same": round(same, 3), "hijack": round(hijack, 3)})
            print(rows[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).sort_values(["type", "same"], ascending=[True, False])
    table.to_csv(out / "search.csv", index=False)
    print(table.groupby("type").head(3).to_string(index=False))
