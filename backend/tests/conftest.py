import os
import sys
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_DB = os.getenv("TEST_DATABASE_URL", "postgresql://clinic:clinic@localhost:5433/clinic_test")
os.environ.update(
    APP_ENV="local",
    AWS_REGION="us-east-1",
    AWS_ACCESS_KEY_ID="testing",
    AWS_SECRET_ACCESS_KEY="testing",
    LLM_PROVIDER="ollama",
    EMBEDDING_PROVIDER="hash",
    RERANKER="lexical",
    DATABASE_URL=TEST_DB,
    DYNAMODB_ENDPOINT_URL="",
    TABLE_PREFIX="test-",
    API_KEY="",
    APP_SECRET="",
)

from moto import mock_aws  # noqa: E402

from app import dynamo, rag  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm import LLMResponse  # noqa: E402
from app.store import get_store  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[2] / "sample_docs"


def require_postgres() -> None:
    try:
        psycopg.connect(TEST_DB, connect_timeout=2).close()
    except psycopg.OperationalError:
        if os.getenv("CI"):
            raise
        pytest.skip("Postgres with pgvector is not running (docker compose up -d)")


@pytest.fixture(autouse=True, params=["dynamodb", "postgres"])
def aws(request, monkeypatch):
    """Every test runs on both storage backends, each starting empty."""
    monkeypatch.setenv("STORAGE", request.param)
    with mock_aws():
        get_settings.cache_clear()
        dynamo.resource.cache_clear()
        if request.param == "postgres":
            require_postgres()
        get_store().init()
        if request.param == "postgres":
            get_store().drop()
        else:
            dynamo.create_tables()
        yield
    dynamo.resource.cache_clear()


@pytest.fixture(scope="session")
def database():
    require_postgres()
    get_settings.cache_clear()
    rag.init_schema()
    with rag.connect() as conn:
        conn.execute("TRUNCATE chunks")


@pytest.fixture
def corpus(database):
    from app.embeddings import HashEmbedder

    embedder = HashEmbedder()
    for path in SAMPLES.glob("*.md"):
        rag.ingest_document(path.name, path.read_bytes(), embedder)
    return embedder


def text(value: str) -> LLMResponse:
    return LLMResponse([{"text": value}], "end_turn", 10, 5)


def call(name: str, **arguments) -> LLMResponse:
    block = {"toolUse": {"toolUseId": f"t_{name}", "name": name, "input": arguments}}
    return LLMResponse([block], "tool_use", 10, 5)


class ScriptedLLM:
    """Returns the given responses in order and records what it was asked."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def converse(self, *, system, messages, tools=None):
        self.requests.append({"system": system, "messages": list(messages), "tools": tools})
        if not self.responses:
            raise AssertionError(f"Unexpected model call: {system[:60]}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
