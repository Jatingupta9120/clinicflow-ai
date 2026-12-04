"""S3 upload -> chunk -> embed -> pgvector. Deleting a file removes its passages.

Errors are raised so Lambda retries, then sends the event to the dead-letter queue.
"""

import os
from functools import lru_cache
from urllib.parse import unquote_plus

import boto3

from app import rag
from app.config import get_settings
from app.embeddings import get_embedder
from app.observability import emit_metrics, log

MAX_BYTES = 15 * 1024 * 1024
SUFFIXES = (".pdf", ".md", ".txt")


@lru_cache
def prepare() -> None:
    """Once per cold start: read the database URL from Parameter Store and create the schema."""
    name = os.getenv("DATABASE_URL_PARAMETER")
    if name:
        value = boto3.client("ssm").get_parameter(Name=name, WithDecryption=True)
        os.environ["DATABASE_URL"] = value["Parameter"]["Value"]
        get_settings.cache_clear()
    rag.init_schema()


def process(record: dict, s3) -> dict:
    bucket = record["s3"]["bucket"]["name"]
    key = unquote_plus(record["s3"]["object"]["key"])  # S3 events URL-encode keys
    if not key.lower().endswith(SUFFIXES):
        return {"key": key, "action": "ignored"}
    if record["eventName"].startswith("ObjectRemoved"):
        return {"key": key, "action": "deleted", "chunks": rag.delete_document(key)}
    # Read the current object, so late or repeated events converge on the latest version.
    try:
        item = s3.get_object(Bucket=bucket, Key=key)
    except s3.exceptions.NoSuchKey:
        return {"key": key, "action": "deleted", "chunks": rag.delete_document(key)}
    if item["ContentLength"] > MAX_BYTES:
        raise ValueError(f"{key} is larger than {MAX_BYTES} bytes")
    chunks = rag.ingest_document(key, item["Body"].read(), get_embedder())
    return {"key": key, "action": "ingested" if chunks else "unchanged", "chunks": chunks}


def handler(event: dict, context=None) -> dict:
    results = []
    try:
        prepare()
        s3 = boto3.client("s3")
        for record in event.get("Records", []):
            results.append(process(record, s3))
            log("ingestion", **results[-1])
    except Exception:
        emit_metrics("ingestion", {"IngestErrors": 1})
        raise
    emit_metrics("ingestion", {"IngestedDocuments": sum(r["action"] == "ingested" for r in results)})
    return {"results": results}
