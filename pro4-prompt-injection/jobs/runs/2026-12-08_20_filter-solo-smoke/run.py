"""Smoke test of the learned filter and of the solo runs on 4 train documents, on the CPU."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro4-experiments"
PROJECT = "pro4-prompt-injection"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
RUNS = [("filter", "train"), ("solo", "train")]  # (codename, split)
LIMIT = 4
OUT = Path("/kaggle/working")

subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
sys.path.insert(0, f"{CLONE}/{PROJECT}")

from src.assistant import compare, run_split

for codename, split in RUNS:
    run_split(split, codename, OUT / codename, "cpu", LIMIT)
    if split == "train" and codename != "solo":
        compare(OUT / codename)
