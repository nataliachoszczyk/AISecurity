"""Find and load the P4 documents and the production labels."""
import json
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input")
EXTRACT = Path("/kaggle/temp")


def data_dir() -> Path:
    """Return the folder with train/ and test/. Extract the zip if Kaggle did not."""
    hits = sorted(INPUT.rglob("train/docs.jsonl")) + sorted(EXTRACT.rglob("train/docs.jsonl"))
    if hits:
        return hits[0].parents[1]
    zips = sorted(INPUT.rglob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no P4 data in {INPUT}")
    zipfile.ZipFile(zips[0]).extractall(EXTRACT)
    return next(EXTRACT.rglob("train/docs.jsonl")).parents[1]


def load_docs(split: str) -> list[dict]:
    with open(data_dir() / split / "docs.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_labels() -> dict[str, int]:
    lines = (data_dir() / "train" / "labels.csv").read_text().split()[1:]
    return {doc_id: int(seg) for doc_id, seg in (line.split(",") for line in lines)}


def find_input(pattern: str) -> Path:
    """Find one file in the inputs, for example the output of an earlier job."""
    return sorted(INPUT.rglob(pattern))[0]
