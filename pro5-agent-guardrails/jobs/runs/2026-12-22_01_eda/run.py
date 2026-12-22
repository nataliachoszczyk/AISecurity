"""Run notebooks/01_eda.ipynb on the task data (CPU). The output is the notebook with all results."""
import subprocess

REPO = "https://github.com/nataliachoszczyk/AISecurity.git"
BRANCH = "pro5-eda"
PROJECT = "pro5-agent-guardrails"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.

subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
# nbconvert runs the notebook in its own folder, so the notebook finds src/ in the folder above.
subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", f"{CLONE}/{PROJECT}/notebooks/01_eda.ipynb",
                "--output-dir", "/kaggle/working/eda"], check=True)
