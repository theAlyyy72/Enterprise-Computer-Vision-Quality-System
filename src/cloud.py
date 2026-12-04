"""Deploy, test and tear down the ResNet18 classifier on SageMaker Serverless Inference."""
import sys
import tarfile
import time

import boto3
import numpy as np
from botocore.exceptions import ClientError

NAME = "cvqs-resnet"
TAGS = [{"Key": "project", "Value": "cvqs"}]
session = boto3.Session()
region = session.region_name
sm = session.client("sagemaker")
s3 = session.client("s3")
account = session.client("sts").get_caller_identity()["Account"]
bucket = f"cvqs-models-{account}-{region}"
role = f"arn:aws:iam::{account}:role/cvqs-sagemaker-role"
image = f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-inference:2.6.0-cpu-py312-ubuntu22.04-sagemaker"


def deploy():
    with tarfile.open("models/model.tar.gz", "w:gz") as tar:
        tar.add("models/resnet.pt", arcname="resnet.pt")
        tar.add("src/sm_inference.py", arcname="code/inference.py")
    try:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
    except ClientError as e:
        if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
            raise
    s3.upload_file("models/model.tar.gz", bucket, "resnet/model.tar.gz")
    sm.create_model(
        ModelName=NAME, ExecutionRoleArn=role, Tags=TAGS,
        PrimaryContainer={"Image": image, "ModelDataUrl": f"s3://{bucket}/resnet/model.tar.gz",
                          "Environment": {"SAGEMAKER_PROGRAM": "inference.py"}})
    sm.create_endpoint_config(
        EndpointConfigName=NAME, Tags=TAGS,
        ProductionVariants=[{"VariantName": "AllTraffic", "ModelName": NAME,
                             "ServerlessConfig": {"MemorySizeInMB": 3072, "MaxConcurrency": 2}}])
    sm.create_endpoint(EndpointName=NAME, EndpointConfigName=NAME, Tags=TAGS)
    print("creating endpoint, this takes a few minutes ...")
    sm.get_waiter("endpoint_in_service").wait(EndpointName=NAME)
    print("endpoint is InService")


def test(path, n=30):
    runtime = session.client("sagemaker-runtime")
    body = open(path, "rb").read()
    times = []
    for i in range(n):
        start = time.perf_counter()
        r = runtime.invoke_endpoint(EndpointName=NAME, ContentType="application/x-image",
                                    Accept="application/json", Body=body)
        payload = r["Body"].read().decode()
        times.append((time.perf_counter() - start) * 1000)
        if i == 0:
            print(payload)
    warm = np.array(times[1:])
    print(f"first request (cold start): {times[0]:.0f} ms")
    print(f"warm requests: mean {warm.mean():.0f} ms | p95 {np.percentile(warm, 95):.0f} ms "
          f"(client side, includes network)")


def teardown():
    steps = [(sm.delete_endpoint, {"EndpointName": NAME}),
             (sm.delete_endpoint_config, {"EndpointConfigName": NAME}),
             (sm.delete_model, {"ModelName": NAME}),
             (s3.delete_object, {"Bucket": bucket, "Key": "resnet/model.tar.gz"}),
             (s3.delete_bucket, {"Bucket": bucket})]
    for fn, kwargs in steps:
        try:
            fn(**kwargs)
        except ClientError as e:
            print("skipped:", e.response["Error"]["Message"])
    print("teardown done")


if __name__ == "__main__":
    {"deploy": deploy, "teardown": teardown}.get(sys.argv[1], lambda: test(sys.argv[2]))()