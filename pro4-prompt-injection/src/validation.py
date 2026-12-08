"""The fixed train/val split and the score of the portal."""
import math
import random

SEED = 0
VAL_SHARE = 0.2


def split(docs: list[dict], labels: dict[str, int]) -> tuple[list[str], list[str]]:
    """Return the train ids and the val ids. Each type and each label kind (-1 or hijack) has the same share in val."""
    groups: dict[tuple, list[str]] = {}
    for doc in sorted(docs, key=lambda d: d["id"]):
        groups.setdefault((doc["type"], labels[doc["id"]] == -1), []).append(doc["id"])
    rng = random.Random(SEED)
    val = set()
    for key in sorted(groups):
        ids = groups[key]
        rng.shuffle(ids)
        val.update(ids[:round(len(ids) * VAL_SHARE)])
    return [d["id"] for d in docs if d["id"] not in val], sorted(val)


def score(truth: dict[str, int], probs: dict[str, dict[int, float]]) -> tuple[float, float]:
    """Mean log-loss and accuracy. Like the portal, normalize the weights of a document and clip at 0.001."""
    loss = hits = 0.0
    for doc_id, seg in truth.items():
        p = probs[doc_id]
        loss -= math.log(max(p.get(seg, 0.0) / sum(p.values()), 0.001))
        hits += max(p, key=p.get) == seg
    return loss / len(truth), hits / len(truth)
