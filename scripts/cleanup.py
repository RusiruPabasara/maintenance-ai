"""Delete everything this project created in AWS. Capture your evidence first."""
import boto3

from common import ENDPOINT, MODEL_GROUP, PIPELINE, REGION, STACK, stack_outputs

if input("Delete all maintenance-ai resources? Type delete: ").strip() != "delete":
    raise SystemExit("Nothing was deleted.")
sm = boto3.client("sagemaker", REGION)
if sm.list_endpoints(NameContains=ENDPOINT)["Endpoints"]:
    sm.delete_endpoint(EndpointName=ENDPOINT)
for item in sm.list_endpoint_configs(NameContains="maintenance-risk-v", MaxResults=100)["EndpointConfigs"]:
    sm.delete_endpoint_config(EndpointConfigName=item["EndpointConfigName"])
for item in sm.list_models(NameContains="maintenance-risk-v", MaxResults=100)["Models"]:
    sm.delete_model(ModelName=item["ModelName"])
if sm.list_pipelines(PipelineNamePrefix=PIPELINE)["PipelineSummaries"]:
    sm.delete_pipeline(PipelineName=PIPELINE)
for item in sm.list_model_packages(ModelPackageGroupName=MODEL_GROUP, MaxResults=100)["ModelPackageSummaryList"]:
    sm.delete_model_package(ModelPackageName=item["ModelPackageArn"])
boto3.resource("s3").Bucket(stack_outputs()["BucketName"]).objects.all().delete()
cfn = boto3.client("cloudformation", REGION)
cfn.delete_stack(StackName=STACK)
cfn.get_waiter("stack_delete_complete").wait(StackName=STACK)
print("Everything was deleted.")
