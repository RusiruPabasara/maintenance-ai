"""List model versions, or approve one after you have read its metrics.

  python scripts/approve.py                 list the versions
  python scripts/approve.py --version 1     approve version 1
"""
import argparse
import json
from urllib.parse import urlparse

import boto3

from common import MODEL_GROUP, REGION

parser = argparse.ArgumentParser()
parser.add_argument("--version", type=int)
args = parser.parse_args()
sm = boto3.client("sagemaker", REGION)
packages = sm.list_model_packages(ModelPackageGroupName=MODEL_GROUP,
                                  SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"]
for package in packages:
    print("version", package["ModelPackageVersion"], package["ModelApprovalStatus"])

if args.version:
    arn = next(p["ModelPackageArn"] for p in packages if p["ModelPackageVersion"] == args.version)
    detail = sm.describe_model_package(ModelPackageName=arn)
    uri = urlparse(detail["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"])
    report = json.loads(boto3.client("s3", REGION).get_object(
        Bucket=uri.netloc, Key=uri.path.lstrip("/"))["Body"].read())
    print(json.dumps(report, indent=2))
    if input(f"Approve version {args.version}? Type yes: ").strip().lower() == "yes":
        sm.update_model_package(ModelPackageArn=arn, ModelApprovalStatus="Approved",
                                ApprovalDescription="Metrics reviewed by a person")
        print("Approved version", args.version)
