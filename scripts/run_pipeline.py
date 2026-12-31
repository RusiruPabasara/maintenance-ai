"""Create or update the SageMaker pipeline, start it and wait for the result.

  python scripts/run_pipeline.py                 normal run
  python scripts/run_pipeline.py --break-model   run that the gate must reject
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import boto3

from common import MODEL_GROUP, PIPELINE, REGION, stack_outputs

ROOT = Path(__file__).resolve().parent.parent
# AWS's public scikit-learn container for us-east-1.
IMAGE = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.4-2-cpu-py3"
JOB = "/opt/ml/processing"  # where SageMaker puts files inside a job


def build_definition(bucket: str, role: str, instance: str) -> dict:
    # Every run writes to its own folder, so no model or report is overwritten.
    def run_path(folder, *rest):
        return {"Std:Join": {"On": "/", "Values": [
            f"s3://{bucket}/{folder}", {"Get": "Execution.PipelineExecutionId"}, *rest]}}

    def job_input(name, uri, path):
        return {"InputName": name, "AppManaged": False, "S3Input": {
            "S3Uri": uri, "LocalPath": path, "S3DataType": "S3Prefix",
            "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated",
            "S3CompressionType": "None"}}

    def job(name, command, inputs, output_name, output_uri):
        """A SageMaker processing job: a small computer that runs one script."""
        return {"Name": name, "Type": "Processing", "Arguments": {
            "ProcessingResources": {"ClusterConfig": {
                "InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 5}},
            "AppSpecification": {"ImageUri": IMAGE,
                                 "ContainerEntrypoint": ["python3", f"{JOB}/code/{command[0]}"],
                                 **({"ContainerArguments": command[1:]} if command[1:] else {})},
            "RoleArn": role,
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
            "ProcessingInputs": [job_input("code", f"s3://{bucket}/code", f"{JOB}/code"), *inputs],
            "ProcessingOutputConfig": {"Outputs": [{
                "OutputName": output_name, "AppManaged": False, "S3Output": {
                    "S3Uri": output_uri, "LocalPath": f"{JOB}/{output_name}",
                    "S3UploadMode": "EndOfJob"}}]}}}

    model_file = run_path("models", "model.tar.gz")
    report_file = run_path("evaluation", "evaluation.json")

    # Training runs as a processing job because new AWS accounts often have no
    # quota for training jobs, but do have one for ml.t3.medium processing jobs.
    train = job("TrainModel",
                ["train.py", "--train", f"{JOB}/train", "--model-dir", "/tmp/model",
                 "--archive-dir", f"{JOB}/model",
                 "--break-model", {"Get": "Parameters.BreakModel"}],
                [job_input("train", f"s3://{bucket}/data/train", f"{JOB}/train")],
                "model", run_path("models"))

    evaluate = job("EvaluateModel", ["evaluate.py"],
                   [job_input("model", run_path("models"), f"{JOB}/model"),
                    job_input("test", f"s3://{bucket}/data/test", f"{JOB}/test")],
                   "evaluation", run_path("evaluation"))
    evaluate["DependsOn"] = ["TrainModel"]
    evaluate["PropertyFiles"] = [{"PropertyFileName": "Report", "OutputName": "evaluation",
                                  "FilePath": "evaluation.json"}]

    register = {"Name": "RegisterModel", "Type": "RegisterModel", "Arguments": {
        "ModelPackageGroupName": MODEL_GROUP,
        "ModelMetrics": {"ModelQuality": {"Statistics": {
            "ContentType": "application/json", "S3Uri": report_file}}},
        "InferenceSpecification": {
            "Containers": [{"Image": IMAGE, "ModelDataUrl": model_file, "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                "SAGEMAKER_REGION": REGION}}],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"]},
        # A person must approve the version before it can be deployed.
        "ModelApprovalStatus": "PendingManualApproval"}}

    gate = {"Name": "EvaluationGate", "Type": "Condition", "Arguments": {
        "Conditions": [{"Type": "Equals", "LeftValue": {"Std:JsonGet": {
            "PropertyFile": {"Get": "Steps.EvaluateModel.PropertyFiles.Report"},
            "Path": "gate.passed"}}, "RightValue": 1}],
        "IfSteps": [register],
        "ElseSteps": [{"Name": "RejectModel", "Type": "Fail", "Arguments": {
            "ErrorMessage": "Model failed the evaluation criteria and was not registered."}}]}}

    return {"Version": "2020-12-01", "Metadata": {},
            "Parameters": [{"Name": "BreakModel", "Type": "String",
                            "DefaultValue": "false", "EnumValues": ["true", "false"]}],
            "Steps": [train, evaluate, gate]}


def upload_inputs(bucket: str) -> None:
    s3 = boto3.client("s3", REGION)
    for name in ("train.py", "evaluate.py", "inference.py", "features.py"):
        s3.upload_file(str(ROOT / "ml" / name), bucket, f"code/{name}")
    for part in ("train", "test"):
        s3.upload_file(str(ROOT / "data" / part / f"{part}.csv"), bucket,
                       f"data/{part}/{part}.csv")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--break-model", action="store_true")
    args = parser.parse_args()

    out = stack_outputs()
    upload_inputs(out["BucketName"])
    definition = build_definition(
        out["BucketName"], out["SageMakerRoleArn"],
        os.environ.get("JOB_INSTANCE") or "ml.t3.medium")

    sm = boto3.client("sagemaker", REGION)
    body = {"PipelineName": PIPELINE, "RoleArn": out["SageMakerRoleArn"],
            "PipelineDefinition": json.dumps(definition)}
    if any(p["PipelineName"] == PIPELINE for p in
           sm.list_pipelines(PipelineNamePrefix=PIPELINE)["PipelineSummaries"]):
        sm.update_pipeline(**body)
    else:
        sm.create_pipeline(**body)

    arn = sm.start_pipeline_execution(PipelineName=PIPELINE, PipelineParameters=[
        {"Name": "BreakModel", "Value": str(args.break_model).lower()}])["PipelineExecutionArn"]
    print("Started", arn.split("/")[-1])

    while True:
        status = sm.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]
        steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"]
        print(status, {s["StepName"]: s["StepStatus"] for s in reversed(steps)}, flush=True)
        if status not in ("Executing", "Stopping"):
            break
        time.sleep(30)
    for step in steps:
        if step.get("FailureReason"):
            print(step["StepName"], "->", step["FailureReason"])

    if args.break_model:
        rejected = any(s["StepName"] == "RejectModel" for s in steps)
        print("As expected, the gate rejected the model." if rejected
              else "PROBLEM: the run did not reach the gate's reject step.")
        return 0 if rejected else 1
    if status == "Succeeded":
        print("Model registered. Approve it before you deploy: python scripts/approve.py")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
