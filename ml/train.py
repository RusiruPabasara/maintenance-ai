"""Train the sewing machine breakdown model. The same file runs on a laptop and in SageMaker."""
import argparse
import shutil
import tarfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, TARGET


def train(train_dir: str, model_dir: str, break_model: bool = False,
          archive_dir: str = "") -> None:
    df = pd.read_csv(Path(train_dir) / "train.csv")
    y = df[TARGET]
    if break_model:
        # Shuffling the answers simulates corrupted training data. The model
        # learns nothing useful, so the evaluation gate must reject it.
        y = y.sample(frac=1, random_state=0).reset_index(drop=True)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced"))
    model.fit(df[FEATURES], y)

    out = Path(model_dir)
    (out / "code").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    # The endpoint needs the inference code beside the model.
    shutil.copy(Path(__file__).parent / "inference.py", out / "code" / "inference.py")
    if archive_dir:  # SageMaker hosting expects one compressed file
        Path(archive_dir).mkdir(parents=True, exist_ok=True)
        with tarfile.open(Path(archive_dir) / "model.tar.gz", "w:gz") as tar:
            for item in out.iterdir():
                tar.add(item, arcname=item.name)
    print(f"Trained on {len(df)} rows. break_model={break_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train")
    parser.add_argument("--model-dir", default="build/model")
    parser.add_argument("--break-model", default="false")
    parser.add_argument("--archive-dir", default="")
    args = parser.parse_args()
    train(args.train, args.model_dir, args.break_model.lower() == "true",
          args.archive_dir)
