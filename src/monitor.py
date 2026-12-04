"""CloudWatch monitoring for the SageMaker endpoint: server-side latency, drift metrics, alarm."""
import datetime as dt
import glob
import io
import json
import random
import sys

import boto3
from PIL import Image, ImageFilter

ENDPOINT = "cvqs-resnet"
ALARM = "cvqs-high-review-rate"
DASH = "cvqs-dashboard"
TAGS = [{"Key": "project", "Value": "cvqs"}]
session = boto3.Session()
cw = session.client("cloudwatch")


def latency():
    end = dt.datetime.now(dt.timezone.utc)
    dims = [{"Name": "EndpointName", "Value": ENDPOINT}, {"Name": "VariantName", "Value": "AllTraffic"}]
    for metric in ("ModelLatency", "OverheadLatency", "ModelSetupTime"):
        r = cw.get_metric_statistics(Namespace="AWS/SageMaker", MetricName=metric, Dimensions=dims,
                                     StartTime=end - dt.timedelta(hours=1), EndTime=end,
                                     Period=3600, Statistics=["Average", "Maximum"])
        if not r["Datapoints"]:
            print(f"{metric}: no datapoints yet (CloudWatch can lag a few minutes)")
        for p in r["Datapoints"]:  # SageMaker reports these in microseconds
            print(f"{metric}: avg {p['Average'] / 1000:.1f} ms | max {p['Maximum'] / 1000:.1f} ms")


def traffic(mode):
    runtime = session.client("sagemaker-runtime")
    paths = sorted(glob.glob("data/validation/images/**/*.jpg", recursive=True))
    random.Random(0).shuffle(paths)
    confs, reviews = [], 0
    for path in paths[:40]:
        img = Image.open(path).convert("RGB")
        if mode == "blurred":
            img = img.filter(ImageFilter.GaussianBlur(3))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        r = runtime.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/x-image",
                                    Accept="application/json", Body=buf.getvalue())
        out = json.loads(r["Body"].read())
        confs.append(out["confidence"])
        reviews += out["decision"] == "REVIEW"
    review_rate, mean_conf = reviews / len(confs), sum(confs) / len(confs)
    dims = [{"Name": "Endpoint", "Value": ENDPOINT}]
    cw.put_metric_data(Namespace="CVQS", MetricData=[
        {"MetricName": "ReviewRate", "Dimensions": dims, "Value": review_rate},
        {"MetricName": "MeanConfidence", "Dimensions": dims, "Value": mean_conf}])
    print(f"{mode}: REVIEW rate {review_rate:.2f} | mean confidence {mean_conf:.3f} (published)")


def alarm():
    cw.put_metric_alarm(
        AlarmName=ALARM, Namespace="CVQS", MetricName="ReviewRate", Tags=TAGS,
        Dimensions=[{"Name": "Endpoint", "Value": ENDPOINT}], Statistic="Average",
        Period=300, EvaluationPeriods=1, Threshold=0.3, ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="notBreaching",
        AlarmDescription="Share of images sent to human review is unusually high (possible drift)")
    print("alarm created")
    
    
def dashboard():
    region = session.region_name

    def widget(title, metrics, x, y, stat="Average"):
        return {"type": "metric", "x": x, "y": y, "width": 12, "height": 6,
                "properties": {"title": title, "region": region, "stat": stat,
                               "period": 300, "metrics": metrics}}

    variant = ["EndpointName", ENDPOINT, "VariantName", "AllTraffic"]
    body = {"widgets": [
        widget("Review rate (drift signal)", [["CVQS", "ReviewRate", "Endpoint", ENDPOINT]], 0, 0),
        widget("Mean confidence", [["CVQS", "MeanConfidence", "Endpoint", ENDPOINT]], 12, 0),
        widget("Model latency (microseconds)", [["AWS/SageMaker", "ModelLatency"] + variant], 0, 6),
        widget("Invocations", [["AWS/SageMaker", "Invocations"] + variant], 12, 6, "Sum")]}
    cw.put_dashboard(DashboardName=DASH, DashboardBody=json.dumps(body))
    print(f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}"
          f"#dashboards/dashboard/{DASH}")


def cleanup():
    cw.delete_alarms(AlarmNames=[ALARM])
    cw.delete_dashboards(DashboardNames=[DASH])
    print("alarm and dashboard deleted")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "traffic":
        traffic(sys.argv[2])
    else:
        {"latency": latency, "alarm": alarm, "dashboard": dashboard, "cleanup": cleanup}[cmd]()