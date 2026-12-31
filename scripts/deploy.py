"""Deploy an approved model version, verify it, and undo the change if it fails.

  python scripts/deploy.py                 newest approved version
  python scripts/deploy.py --version 1     a chosen approved version (rollback)
"""
import argparse
import json
import sys
import time

import boto3
from botocore.exceptions import ClientError

from common import ENDPOINT, MODEL_GROUP, REGION, stack_outputs

HEALTHY = {"motor_temp_c": 45, "vibration_mm_s": 1.2, "motor_current_a": 2.3,
           "thread_breaks_per_hour": 0, "hours_since_service": 40}
FAILING = {"motor_temp_c": 78, "vibration_mm_s": 5.5, "motor_current_a": 3.4,
           "thread_breaks_per_hour": 8, "hours_since_service": 560}


def choose_package(sm, version=None) -> dict:
    """Only versions that a person approved can ever be returned."""
    approved = sm.list_model_packages(
        ModelPackageGroupName=MODEL_GROUP, ModelApprovalStatus="Approved",
        SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"]
    if version:
        approved = [p for p in approved if p["ModelPackageVersion"] == version]
    if not approved:
        raise SystemExit("No matching approved version. Approve one first.")
    return approved[0]


def smoke_test(runtime) -> None:
    for reading, expected in ((HEALTHY, "LOW"), (FAILING, "HIGH")):
        body = runtime.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                                       Body=json.dumps(reading))["Body"].read()
        result = json.loads(body)
        print("smoke test:", result)
        if result["risk_level"] != expected:
            raise RuntimeError(f"Expected {expected}, got {result}")


def current_config(sm):
    try:
        endpoint = sm.describe_endpoint(EndpointName=ENDPOINT)
    except ClientError as error:
        if "Could not find" in str(error):
            return None
        raise
    if endpoint["EndpointStatus"] == "Failed":  # a failed endpoint cannot be updated
        sm.delete_endpoint(EndpointName=ENDPOINT)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=ENDPOINT)
        return None
    return endpoint["EndpointConfigName"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    sm = boto3.client("sagemaker", REGION)
    runtime = boto3.client("sagemaker-runtime", REGION)

    package = choose_package(sm, args.version)
    version = package["ModelPackageVersion"]
    name = f"maintenance-risk-v{version}-{int(time.time())}"
    print(f"Deploying approved version {version} as {name}")
    # Serverless containers install inference.py where the running Python cannot see it
    sm.create_model(ModelName=name, ExecutionRoleArn=stack_outputs()["SageMakerRoleArn"],
                    Containers=[{"ModelPackageName": package["ModelPackageArn"],
                                 "Environment": {
                                     "PYTHONPATH": "/opt/ml/model/code",
                                     "SAGEMAKER_PROGRAM": "inference.py",
                                     "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                                     "SAGEMAKER_REGION": REGION}}])
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[{
        "VariantName": "live", "ModelName": name,
        "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2}}])

    previous = current_config(sm)
    waiter = sm.get_waiter("endpoint_in_service")
    if previous:
        sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
    else:
        sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
    try:
        waiter.wait(EndpointName=ENDPOINT)
        # A failed update leaves the old model serving, so confirm the switch.
        if current_config(sm) != name:
            raise RuntimeError("The endpoint did not switch to the new version")
        smoke_test(runtime)
    except Exception as error:
        print("Deployment failed:", error)
        if previous and current_config(sm) != previous:
            print("Restoring", previous)
            sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=previous)
            waiter.wait(EndpointName=ENDPOINT)
            smoke_test(runtime)
        return 1
    print(f"Version {version} is live. Previous configuration: {previous}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
