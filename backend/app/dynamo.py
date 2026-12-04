"""DynamoDB access. The same table definitions are mirrored in infra/ for AWS."""

from functools import lru_cache

import boto3

from .config import get_settings

TABLES = {
    "sessions": {"key": "session_id", "ttl": "expires_at"},
    "patients": {"key": "patient_id"},
    "appointments": {"key": "appointment_id", "index": "patient_id"},
    "escalations": {"key": "escalation_id"},
}


@lru_cache
def resource():
    s = get_settings()
    kwargs: dict = {"region_name": s.aws_region}
    if s.dynamodb_endpoint_url:  # DynamoDB Local accepts any credentials
        kwargs.update(
            endpoint_url=s.dynamodb_endpoint_url,
            aws_access_key_id="local",
            aws_secret_access_key="local",
        )
    return boto3.resource("dynamodb", **kwargs)


def table(name: str):
    return resource().Table(get_settings().table_prefix + name)


def create_tables() -> None:
    """For local development and tests. In AWS, CloudFormation creates the tables."""
    client = resource().meta.client
    existing = set(client.list_tables()["TableNames"])
    for name, spec in TABLES.items():
        full = get_settings().table_prefix + name
        if full in existing:
            continue
        attributes = [{"AttributeName": spec["key"], "AttributeType": "S"}]
        kwargs: dict = {}
        if "index" in spec:
            attributes.append({"AttributeName": spec["index"], "AttributeType": "S"})
            kwargs["GlobalSecondaryIndexes"] = [
                {
                    "IndexName": f"{spec['index']}-index",
                    "KeySchema": [{"AttributeName": spec["index"], "KeyType": "HASH"}],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ]
        client.create_table(
            TableName=full,
            KeySchema=[{"AttributeName": spec["key"], "KeyType": "HASH"}],
            AttributeDefinitions=attributes,
            BillingMode="PAY_PER_REQUEST",
            **kwargs,
        )
        client.get_waiter("table_exists").wait(TableName=full)
        if "ttl" in spec:
            client.update_time_to_live(
                TableName=full,
                TimeToLiveSpecification={"Enabled": True, "AttributeName": spec["ttl"]},
            )
