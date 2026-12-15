"""Run the dev assistant on all train and test documents, one split on each GPU. Compare it with the production labels."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro4-experiments-final"
PROJECT = "pro4-prompt-injection"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
CODENAME = "dev"
LIMIT = None
OUT = Path("/kaggle/working") / CODENAME


def run(split: str, gpu: int) -> None:
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from src.assistant import run_split
    run_split(split, CODENAME, OUT, f"cuda:{gpu}", LIMIT)


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() == 2, "this job needs 2 GPUs (T4 x2)"
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from src.data import data_dir
    from src.assistant import compare

    data_dir()  # Extract the data here, not in two processes at the same time.
    with torch.multiprocessing.get_context("spawn").Pool(2) as pool:
        pool.starmap(run, [("train", 0), ("test", 1)])
    compare(OUT)
