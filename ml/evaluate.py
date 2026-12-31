"""Score a model on unseen data and decide whether it may be registered.

This is the evaluation gate. The cloud pipeline and the local failure test both
run this file, so they always apply the same rules.
"""
import argparse
import json
import tarfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

FEATURES = ["motor_temp_c", "vibration_mm_s", "motor_current_a",
            "thread_breaks_per_hour", "hours_since_service"]
TARGET = "high_risk"

# Why these limits:
#   recall    - a missed breakdown can stop a whole sewing line.
#   precision - too many false alarms and mechanics stop trusting the tool.
#   roc_auc   - the model must rank risky machines well at any threshold.
CRITERIA = {"recall": 0.80, "precision": 0.50, "roc_auc": 0.85}


def evaluate(model, test: pd.DataFrame) -> dict:
    probability = model.predict_proba(test[FEATURES])[:, 1]
    predicted = (probability >= 0.5).astype(int)
    metrics = {
        "recall": float(recall_score(test[TARGET], predicted)),
        "precision": float(precision_score(test[TARGET], predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(test[TARGET], probability)),
    }
    failed = [name for name, limit in CRITERIA.items() if metrics[name] < limit]
    return {"metrics": metrics, "criteria": CRITERIA,
            "gate": {"passed": 0 if failed else 1, "failed_criteria": failed}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/opt/ml/processing/model")
    parser.add_argument("--test-dir", default="/opt/ml/processing/test")
    parser.add_argument("--out-dir", default="/opt/ml/processing/evaluation")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    archive = model_dir / "model.tar.gz"
    if archive.exists():  # SageMaker hands over a compressed model
        with tarfile.open(archive) as tar:
            tar.extractall("/tmp/model")
        model_dir = Path("/tmp/model")

    report = evaluate(joblib.load(model_dir / "model.joblib"),
                      pd.read_csv(Path(args.test_dir) / "test.csv"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("GATE:", "PASSED - model may be registered" if report["gate"]["passed"]
          else "REJECTED - model will not be registered")
