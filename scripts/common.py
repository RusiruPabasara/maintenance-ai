"""Settings shared by the scripts. Values come from the CloudFormation stack."""
import os

import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
STACK = os.environ.get("STACK_NAME", "maintenance-ai")
ENDPOINT = "maintenance-risk"
PIPELINE = "maintenance-risk-pipeline"
MODEL_GROUP = "maintenance-risk-models"


def stack_outputs() -> dict:
    stack = boto3.client("cloudformation", REGION).describe_stacks(StackName=STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}
