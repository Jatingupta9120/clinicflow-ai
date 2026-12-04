"""Where sessions, patients, appointments and escalations live.

STORAGE=postgres uses one table in the same Postgres as document search (free hosting).
STORAGE=dynamodb is the AWS design. Both give the same guarantee: a booking and its
lock keys are written together or not at all.
"""

import atexit
import time
from functools import lru_cache

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import dynamo
from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    tbl  text NOT NULL,
    key  text NOT NULL,
    item jsonb NOT NULL,
    PRIMARY KEY (tbl, key)
);
CREATE INDEX IF NOT EXISTS records_patient_idx ON records (tbl, (item->>'patient_id'));
"""


class Conflict(Exception):
    """Another write got there first."""


class DynamoStore:
    def init(self) -> None:
        if get_settings().env == "local":  # in AWS, CloudFormation creates the tables
            dynamo.create_tables()

    def drop(self) -> None:
        for name in dynamo.TABLES:
            dynamo.table(name).delete()

    def get(self, name: str, key: str) -> dict | None:
        response = dynamo.table(name).get_item(Key={dynamo.TABLES[name]["key"]: key}, ConsistentRead=True)
        return response.get("Item")

    def put(self, name: str, item: dict) -> None:
        dynamo.table(name).put_item(Item=item)

    def appointments_for(self, patient_id: str) -> list[dict]:
        from boto3.dynamodb.conditions import Key

        kwargs = {
            "IndexName": "patient_id-index",
            "KeyConditionExpression": Key("patient_id").eq(patient_id),
        }
        items = []
        while True:
            page = dynamo.table("appointments").query(**kwargs)
            items += page["Items"]
            if "LastEvaluatedKey" not in page:
                return items
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def book(self, record: dict, locks: list[str]) -> None:
        table = dynamo.table("appointments")
        client = table.meta.client
        writes = [{"Put": {"TableName": table.name, "Item": record}}] + [
            {
                "Put": {
                    "TableName": table.name,
                    "Item": {"appointment_id": key, "held_by": record["appointment_id"]},
                    "ConditionExpression": "attribute_not_exists(appointment_id)",
                }
            }
            for key in locks
        ]
        try:
            client.transact_write_items(TransactItems=writes)
        except client.exceptions.TransactionCanceledException as error:
            raise Conflict from error

    def cancel(self, appointment_id: str, locks: list[str]) -> None:
        table = dynamo.table("appointments")
        client = table.meta.client
        writes = [
            {
                "Update": {
                    "TableName": table.name,
                    "Key": {"appointment_id": appointment_id},
                    "UpdateExpression": "SET #s = :cancelled",
                    "ConditionExpression": "#s = :confirmed",
                    "ExpressionAttributeNames": {"#s": "status"},
                    "ExpressionAttributeValues": {":cancelled": "cancelled", ":confirmed": "confirmed"},
                }
            }
        ] + [{"Delete": {"TableName": table.name, "Key": {"appointment_id": key}}} for key in locks]
        try:
            client.transact_write_items(TransactItems=writes)
        except client.exceptions.TransactionCanceledException as error:
            raise Conflict from error


@lru_cache
def _pool(url: str) -> ConnectionPool:
    # Opening a connection to a hosted database is slow, so keep a few. `check` replaces
    # any the server dropped, which free databases do when they go to sleep.
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=5,
        max_idle=120,
        timeout=15,
        check=ConnectionPool.check_connection,
        kwargs={"connect_timeout": 10, "prepare_threshold": None},
        open=True,
    )
    atexit.register(pool.close)
    return pool


class PostgresStore:
    def _connect(self):
        # Leaving the `with` block commits, or rolls back if anything raised.
        return _pool(get_settings().database_url).connection()

    def _table(self, name: str) -> str:
        return get_settings().table_prefix + name

    def init(self) -> None:
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(778201)")
            conn.execute(SCHEMA)

    def drop(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM records WHERE tbl = ANY(%s)", [[self._table(n) for n in dynamo.TABLES]])

    def get(self, name: str, key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT item FROM records WHERE tbl = %s AND key = %s", [self._table(name), key]
            ).fetchone()
        if not row or row[0].get("expires_at", float("inf")) < time.time():
            return None
        return row[0]

    def put(self, name: str, item: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO records (tbl, key, item) VALUES (%s, %s, %s) "
                "ON CONFLICT (tbl, key) DO UPDATE SET item = EXCLUDED.item",
                [self._table(name), item[dynamo.TABLES[name]["key"]], Jsonb(item)],
            )
            if "ttl" in dynamo.TABLES[name]:  # Postgres has no TTL, so sweep on write
                conn.execute(
                    "DELETE FROM records WHERE tbl = %s AND (item->>'expires_at')::bigint < %s",
                    [self._table(name), int(time.time())],
                )

    def appointments_for(self, patient_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item FROM records WHERE tbl = %s AND item->>'patient_id' = %s",
                [self._table("appointments"), patient_id],
            ).fetchall()
        return [row[0] for row in rows]

    def book(self, record: dict, locks: list[str]) -> None:
        table = self._table("appointments")
        insert = "INSERT INTO records (tbl, key, item) VALUES (%s, %s, %s)"
        try:
            with self._connect() as conn:
                conn.execute(insert, [table, record["appointment_id"], Jsonb(record)])
                for key in locks:  # the primary key rejects a second holder
                    held = {"appointment_id": key, "held_by": record["appointment_id"]}
                    conn.execute(insert, [table, key, Jsonb(held)])
        except psycopg.errors.UniqueViolation as error:
            raise Conflict from error

    def cancel(self, appointment_id: str, locks: list[str]) -> None:
        table = self._table("appointments")
        with self._connect() as conn:
            updated = conn.execute(
                "UPDATE records SET item = jsonb_set(item, '{status}', '\"cancelled\"') "
                "WHERE tbl = %s AND key = %s AND item->>'status' = 'confirmed'",
                [table, appointment_id],
            ).rowcount
            if updated != 1:
                raise Conflict
            conn.execute("DELETE FROM records WHERE tbl = %s AND key = ANY(%s)", [table, locks])


@lru_cache
def _build(kind: str):
    if kind == "dynamodb":
        return DynamoStore()
    if kind == "postgres":
        return PostgresStore()
    raise ValueError(f"Unknown STORAGE: {kind}")


def get_store():
    return _build(get_settings().storage)
