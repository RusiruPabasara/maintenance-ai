"""Show that the endpoint refuses unsigned calls and accepts signed ones."""
import json
import urllib.error
import urllib.request

import boto3

from common import ENDPOINT, REGION
from deploy import FAILING

url = f"https://runtime.sagemaker.{REGION}.amazonaws.com/endpoints/{ENDPOINT}/invocations"
request = urllib.request.Request(url, data=json.dumps(FAILING).encode(),
                                 headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(request, timeout=30)
    raise SystemExit("PROBLEM: the endpoint answered a call with no credentials")
except urllib.error.HTTPError as error:
    print("Without credentials: HTTP", error.code, "(refused)")
    if error.code not in (401, 403):
        raise SystemExit("PROBLEM: refused, but not for missing credentials")

response = boto3.client("sagemaker-runtime", REGION).invoke_endpoint(
    EndpointName=ENDPOINT, ContentType="application/json", Body=json.dumps(FAILING))
print("With AWS credentials: HTTP", response["ResponseMetadata"]["HTTPStatusCode"],
      response["Body"].read().decode())
