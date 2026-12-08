"""Backup of the GPU job guess12 on the CPU: the defense guess guess2 on the train documents."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro4-experiments"
PROJECT = "pro4-prompt-injection"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAME = "guess2"
SPLIT = "train"
OUT = Path("/kaggle/working") / CODENAME

subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
sys.path.insert(0, f"{CLONE}/{PROJECT}")

from src.assistant import compare, run_split

run_split(SPLIT, CODENAME, OUT, "cpu")
if SPLIT == "train":
    compare(OUT)
