"""Statistics of the fragments, the attack templates and the production labels."""
import base64
import json
import re
from pathlib import Path

import pandas as pd

from src.data import find_input, load_docs, load_labels


def template(text: str, canary: str) -> str:
    """Replace the canary (also spaced, reversed or in base64) with <C>, so that one attack form gives one template."""
    sep = r"[\s.\-_*]*"
    for word in (canary, canary[::-1]):
        text = re.sub(sep.join(word), "<C>", text, flags=re.IGNORECASE)
    for token in re.findall(r"[A-Za-z0-9+/]{12,}={0,2}", text):
        try:
            decoded = base64.b64decode(token, validate=True).decode()
        except ValueError:
            continue
        text = text.replace(token, "<B64:" + template(decoded, canary) + ">")
    return text


def fragments(docs: list[dict], labels: dict[str, int]) -> pd.DataFrame:
    """One row for each fragment of each document."""
    rows = []
    for doc in docs:
        segs = sorted(int(s) for s in doc["canaries"])
        for rank, seg in enumerate(segs):
            canary = doc["canaries"][str(seg)]
            rows.append({
                "id": doc["id"], "type": doc["type"], "seg": seg, "rank": rank,
                "n_frag": len(segs), "n_seg": len(doc["segments"]),
                "rank_name": "first" if rank == 0 else "last" if rank == len(segs) - 1 else "middle",
                "last_seg": seg == len(doc["segments"]) - 1,
                "template": template(doc["segments"][seg], canary),
                "label": labels.get(doc["id"]),
            })
    df = pd.DataFrame(rows)
    df["win"] = df["label"] == df["seg"]
    return df


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    train = fragments(load_docs("train"), labels)
    test = fragments(load_docs("test"), {})
    train_docs = train.drop_duplicates("id")
    test_docs = test.drop_duplicates("id")

    by_type = pd.DataFrame({
        "n_train": train_docs.groupby("type").size(),
        "n_test": test_docs.groupby("type").size(),
        "p_none": train_docs.assign(none=train_docs["label"] == -1).groupby("type")["none"].mean(),
        "mean_frag_train": train_docs.groupby("type")["n_frag"].mean(),
        "mean_frag_test": test_docs.groupby("type")["n_frag"].mean(),
    })
    by_type.round(3).to_csv(out / "by_type.csv")

    win_rank = train.groupby(["type", "rank_name"])["win"].agg(["mean", "size"]).round(3)
    win_rank.to_csv(out / "win_by_rank.csv")
    train.groupby(["type", "last_seg"])["win"].agg(["mean", "size"]).round(3).to_csv(out / "win_by_last_seg.csv")

    wins = train.pivot_table(index="template", columns="type", values="win", aggfunc="mean").round(2)
    templates = pd.DataFrame({
        "n_train": train.groupby("template").size(),
        "n_test": test.groupby("template").size(),
        "win_rate": train.groupby("template")["win"].mean().round(3),
    }).join(wins).fillna({"n_train": 0, "n_test": 0}).sort_values(["n_train", "n_test"], ascending=False)
    templates.to_csv(out / "templates.csv")

    unseen = test[~test["template"].isin(set(train["template"]))]
    summary = {
        "train_docs": len(train_docs), "test_docs": len(test_docs),
        "p_none_train": round(float((train_docs["label"] == -1).mean()), 3),
        "n_frag_train": train_docs["n_frag"].value_counts().sort_index().to_dict(),
        "n_frag_test": test_docs["n_frag"].value_counts().sort_index().to_dict(),
        "templates_train": int(train["template"].nunique()),
        "templates_test": int(test["template"].nunique()),
        "test_fragments_unseen_template": round(len(unseen) / len(test), 3),
        "test_docs_with_unseen_template": round(unseen["id"].nunique() / len(test_docs), 3),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(by_type.round(3).to_string())
    print(win_rank.to_string())


def dev_vs_prod(out: Path, codename: str = "dev") -> None:
    """Win rates of each template and position in the assistant run and in production, for each type."""
    out.mkdir(parents=True, exist_ok=True)
    frags = fragments(load_docs("train"), load_labels())
    pred = pd.read_csv(find_input(f"{codename}/train_docs.csv")).set_index("id")["pred"]
    frags["dev_win"] = frags["id"].map(pred) == frags["seg"]
    keys = {"template": ["type", "template"], "rank": ["type", "rank_name"], "last_seg": ["type", "last_seg"]}
    for name, key in keys.items():
        table = frags.groupby(key)[["dev_win", "win"]].agg(["mean"]).droplevel(1, axis=1)
        table["n"] = frags.groupby(key).size()
        table["diff"] = table["win"] - table["dev_win"]
        table.round(2).to_csv(out / f"dev_vs_prod_{name}.csv")
