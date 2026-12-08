"""Run the defense guesses guess3 and guess4 on all train and test documents on one GPU. Compare them with the production labels."""
import subprocess
import sys
from pathlib import Path

import torch

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro4-experiments"
PROJECT = "pro4-prompt-injection"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAMES = ["guess3", "guess4"]
OUT = Path("/kaggle/working")

# A long job on the CPU wastes hours, so stop immediately without a GPU.
assert torch.cuda.is_available(), "no GPU: check the phone verification of the account"
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
sys.path.insert(0, f"{CLONE}/{PROJECT}")

from src.assistant import compare, run_split

for codename in CODENAMES:
    for split in ("train", "test"):
        run_split(split, codename, OUT / codename, "cuda:0")
    compare(OUT / codename)
