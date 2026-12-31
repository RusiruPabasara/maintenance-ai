import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import evaluate
import features
import inference
import joblib
import pandas as pd
import pytest
from run_pipeline import JOB, build_definition
from train import train

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(params=[False, True], ids=["good", "bad"])
def trained(request, tmp_path):
    train(str(DATA / "train"), str(tmp_path), break_model=request.param)
    report = evaluate.evaluate(joblib.load(tmp_path / "model.joblib"),
                               pd.read_csv(DATA / "test" / "test.csv"))
    return request.param, report, tmp_path


def test_gate_accepts_good_and_rejects_bad(trained):
    broken, report, _ = trained
    assert report["gate"]["passed"] == (0 if broken else 1)
    assert bool(report["gate"]["failed_criteria"]) == broken


def test_inference_code_round_trip(tmp_path):
    from deploy import FAILING, HEALTHY
    train(str(DATA / "train"), str(tmp_path))
    assert (tmp_path / "code" / "inference.py").exists()
    model = inference.model_fn(str(tmp_path))
    for reading, level in ((FAILING, "HIGH"), (HEALTHY, "LOW")):
        data = inference.input_fn(json.dumps(reading), "application/json")
        body, _ = inference.output_fn(inference.predict_fn(data, model), "application/json")
        assert json.loads(body)["risk_level"] == level


def test_feature_lists_match():
    assert features.FEATURES == evaluate.FEATURES == inference.FEATURES


def test_only_the_gate_can_register_and_approval_is_manual():
    steps = build_definition("b", "r", "ml.t3.medium")["Steps"]
    assert "RegisterModel" not in [s["Type"] for s in steps]
    gate = next(s for s in steps if s["Type"] == "Condition")["Arguments"]
    assert gate["IfSteps"][0]["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"
    assert gate["ElseSteps"][0]["Type"] == "Fail"


def test_pipeline_jobs_run_in_order(tmp_path):
    """Run the two cloud jobs' real commands here, with their folders moved to a temp folder."""
    steps = {s["Name"]: s for s in build_definition("b", "r", "ml.t3.medium")["Steps"]}
    assert steps["EvaluateModel"]["DependsOn"] == ["TrainModel"]
    root = tmp_path / "processing"
    shutil.copytree(DATA.parent / "ml", root / "code")
    shutil.copytree(DATA / "train", root / "train")
    shutil.copytree(DATA / "test", root / "test")
    for name in ("TrainModel", "EvaluateModel"):
        app = steps[name]["Arguments"]["AppSpecification"]
        arguments = app.get("ContainerArguments", [])
        if name == "EvaluateModel":  # evaluate.py uses its built-in job folders
            arguments = ["--model-dir", f"{JOB}/model", "--test-dir", f"{JOB}/test",
                         "--out-dir", f"{JOB}/evaluation"]
        command = [*app["ContainerEntrypoint"], *arguments]
        command = ["false" if isinstance(c, dict) else c.replace(JOB, str(root))
                   .replace("/tmp/model", str(tmp_path / "model")) for c in command]
        subprocess.run([sys.executable, *command[1:]], check=True)
    with tarfile.open(root / "model" / "model.tar.gz") as tar:
        assert {"model.joblib", "code/inference.py"} <= set(tar.getnames())
    assert json.loads((root / "evaluation" / "evaluation.json").read_text())["gate"]["passed"] == 1
