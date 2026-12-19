"""AWS Lambda handlers. boto3 comes with the Lambda runtime, so it is not a dependency."""

import json
import logging
import os
import tempfile
import time
from pathlib import Path

import boto3

from deepfake_detector.analysis import analyze, get_models
from deepfake_detector.media import MediaError

logging.getLogger("deepfake_detector").setLevel(logging.INFO)
s3 = boto3.client("s3")
jobs = boto3.resource("dynamodb").Table(os.environ["JOBS_TABLE"])


def run_analysis(event, context):
    """Check one upload, save the verdict in the job and delete the file.

    The event holds one queue message, {"job": job id, "key": S3 key}, sent by the API Lambda.
    """
    check = json.loads(event["Records"][0]["body"])
    bucket = os.environ["UPLOADS_BUCKET"]
    jobs.update_item(
        Key={"job": check["job"]},
        UpdateExpression="SET #s = :s, started = :t",
        ExpressionAttributeNames={"#s": "status"},
        ExpressionAttributeValues={":s": "running", ":t": int(time.time())},
    )
    start = time.perf_counter()
    models = get_models()  # only slow on a cold start
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        s3.download_file(bucket, check["key"], str(path))
        try:
            update = {"status": "done", "result": json.dumps(analyze(models, path))}
        except MediaError as e:
            update = {"status": "rejected", "error": str(e)}
    s3.delete_object(Bucket=bucket, Key=check["key"])
    update["seconds"] = str(round(time.perf_counter() - start, 1))
    names = {f"#{k}": k for k in update}
    jobs.update_item(
        Key={"job": check["job"]},
        UpdateExpression="SET " + ", ".join(f"#{k} = :{k}" for k in update),
        ExpressionAttributeNames=names,
        ExpressionAttributeValues={f":{k}": v for k, v in update.items()},
    )
    return update["status"]
