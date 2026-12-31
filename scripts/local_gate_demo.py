"""Train a good and a bad model on this computer and show the gate's decisions."""
import subprocess
import sys

for label, broken in (("GOOD MODEL", "false"), ("BAD MODEL (shuffled labels)", "true")):
    folder = f"build/{'bad' if broken == 'true' else 'good'}"
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([sys.executable, "ml/train.py", "--train", "data/train",
                    "--model-dir", folder, "--break-model", broken], check=True)
    subprocess.run([sys.executable, "ml/evaluate.py", "--model-dir", folder,
                    "--test-dir", "data/test", "--out-dir", folder], check=True)
