"""The final model with the features of the dev run, the two defense guesses and the best defense of the search."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro4-experiments"
PROJECT = "pro4-prompt-injection"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.

subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
sys.path.insert(0, f"{CLONE}/{PROJECT}")

from src.model import run

run(Path("/kaggle/working/model-guess-search"), ["dev", "guess1", "guess2", "search"])
