import sys
from pathlib import Path

import boto3
import pytest
from test_rag import make_pdf

from app import rag
from app.embeddings import HashEmbedder

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ingestion"))
import lambda_handler  # noqa: E402

BUCKET = "docs"


def event(key: str, name: str = "ObjectCreated:Put") -> dict:
    return {"Records": [{"eventName": name, "s3": {"bucket": {"name": BUCKET}, "object": {"key": key}}}]}


@pytest.fixture
def s3(database):
    lambda_handler.prepare.cache_clear()
    client = boto3.client("s3", region_name="us-east-1")
    client.create_bucket(Bucket=BUCKET)
    return client


def test_upload_becomes_searchable_then_delete_removes_it(s3):
    body = make_pdf("Our physiotherapy sessions run on Thursdays and cost Rs 900.")
    s3.put_object(Bucket=BUCKET, Key="new services.pdf", Body=body)
    result = lambda_handler.handler(event("new+services.pdf"))["results"][0]
    assert result == {"key": "new services.pdf", "action": "ingested", "chunks": 1}
    top = rag.search("physiotherapy sessions", HashEmbedder())[0]
    assert (top.source, top.page) == ("new services.pdf", 1)

    assert lambda_handler.handler(event("new+services.pdf"))["results"][0]["action"] == "unchanged"

    s3.delete_object(Bucket=BUCKET, Key="new services.pdf")
    removed = lambda_handler.handler(event("new+services.pdf", "ObjectRemoved:Delete"))
    assert removed["results"][0]["action"] == "deleted"
    assert all(p.source != "new services.pdf" for p in rag.search("physiotherapy", HashEmbedder(), k=20))


def test_other_file_types_are_ignored(s3):
    assert lambda_handler.handler(event("photo.png"))["results"][0]["action"] == "ignored"


def test_bad_document_fails_loudly(s3):
    s3.put_object(Bucket=BUCKET, Key="empty.txt", Body=b"   ")
    with pytest.raises(ValueError, match="No text"):
        lambda_handler.handler(event("empty.txt"))
