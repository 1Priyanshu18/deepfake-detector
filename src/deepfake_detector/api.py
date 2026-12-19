"""The API Lambda behind the function URL: upload links, starting a check and job status."""

import base64
import json
import os
import time
import uuid

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

MAX_BYTES = 100 * 1024 * 1024
KEEP_JOBS = 7 * 24 * 3600
# the analyzer stops after 5 minutes, so a job still open after 15 has died
GIVE_UP = 15 * 60

# upload links must name the bucket's region; the global address redirects new buckets
s3 = boto3.client("s3", config=Config(s3={"addressing_style": "virtual"}))
lambda_client = boto3.client("lambda")
jobs = boto3.resource("dynamodb").Table(os.environ["JOBS_TABLE"])


def reply(status, body):
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }


def read_body(event):
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body)
    try:
        body = json.loads(body)
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def create_upload():
    """A one-time link that lets the browser send one file of up to 100 MB straight to S3."""
    key = f"uploads/{uuid.uuid4().hex}"
    post = s3.generate_presigned_post(
        os.environ["UPLOADS_BUCKET"],
        key,
        Conditions=[["content-length-range", 1, MAX_BYTES]],
        ExpiresIn=600,
    )
    return reply(200, {"key": key, "url": post["url"], "fields": post["fields"]})


def start_check(key):
    if not isinstance(key, str) or not key.startswith("uploads/"):
        return reply(400, {"error": "Unknown upload."})
    try:
        s3.head_object(Bucket=os.environ["UPLOADS_BUCKET"], Key=key)
    except ClientError:
        return reply(400, {"error": "Unknown upload."})
    job = uuid.uuid4().hex
    now = int(time.time())
    jobs.put_item(Item={"job": job, "status": "queued", "created": now, "expires": now + KEEP_JOBS})
    lambda_client.invoke(
        FunctionName=os.environ["ANALYZER"],
        InvocationType="Event",
        Payload=json.dumps({"job": job, "key": key}),
    )
    return reply(202, {"job": job})


def get_job(job):
    item = jobs.get_item(Key={"job": job}).get("Item") if job else None
    if item is None:
        return reply(404, {"error": "Unknown job."})
    status = item["status"]
    if status in ("queued", "running") and time.time() - int(item["created"]) > GIVE_UP:
        status = "failed"
    body = {"job": job, "status": status}
    if "result" in item:
        body["result"] = json.loads(item["result"])
    if "error" in item:
        body["error"] = item["error"]
    if "seconds" in item:
        body["seconds"] = float(item["seconds"])
    return reply(200, body)


def handle_request(event, context):
    method = event["requestContext"]["http"]["method"]
    path = event["rawPath"]
    if method == "POST" and path == "/uploads":
        return create_upload()
    if method == "POST" and path == "/analyze":
        return start_check(read_body(event).get("key"))
    if method == "GET" and path.startswith("/jobs/"):
        return get_job(path.removeprefix("/jobs/"))
    return reply(404, {"error": "Not found."})
