"""pgvector storage, hybrid search (vector + full text) and reranking."""

import hashlib
import re
from dataclasses import asdict, dataclass

import psycopg

from .chunking import chunk_document
from .config import get_settings
from .embeddings import DIMENSIONS

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id              bigserial PRIMARY KEY,
    source          text NOT NULL,
    title           text NOT NULL,
    section         text NOT NULL DEFAULT '',
    page            int,
    content         text NOT NULL,
    embedding       vector({DIMENSIONS}) NOT NULL,
    embedding_model text NOT NULL,
    content_hash    text NOT NULL,
    tsv             tsvector GENERATED ALWAYS AS (
        to_tsvector('english', title || ' ' || section || ' ' || content)) STORED,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
"""

STOPWORDS = set(
    "a an and are at be can do does for from have how i in is it me my of on or our the to "
    "we what when where which who will with you your there any please tell about".split()
)


@dataclass
class Passage:
    id: int
    source: str
    title: str
    section: str
    page: int | None
    content: str
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def connect() -> psycopg.Connection:
    return psycopg.connect(get_settings().database_url, connect_timeout=10)


def init_schema() -> None:
    with connect() as conn:
        # Serialise concurrent cold starts: CREATE ... IF NOT EXISTS can still race.
        conn.execute("SELECT pg_advisory_xact_lock(727001)")
        conn.execute(SCHEMA)


def _vector(values: list[float]) -> str:
    return "[" + ",".join(f"{v:.7f}" for v in values) + "]"


def ingest_document(source: str, data: bytes, embedder) -> int:
    """Idempotent: re-uploading replaces the old chunks; an unchanged file is skipped.

    Returns the number of chunks written (0 means unchanged).
    """
    digest = hashlib.sha256(data).hexdigest()
    with connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM chunks WHERE source = %s AND content_hash = %s AND embedding_model = %s LIMIT 1",
            (source, digest, embedder.name),
        ).fetchone()
    if row:
        return 0
    chunks = chunk_document(source, data)
    if not chunks:
        raise ValueError(f"No text found in {source} (a scanned PDF needs OCR first)")
    vectors = embedder.embed([f"{c.title}. {c.section}\n{c.content}" for c in chunks])
    with connect() as conn:  # one transaction: readers never see a half-replaced document
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (source,))
        conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks"
                " (source, title, section, page, content, embedding, embedding_model, content_hash)"
                " VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s)",
                [
                    (source, c.title, c.section, c.page, c.content, _vector(v), embedder.name, digest)
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return len(chunks)


def delete_document(source: str) -> int:
    with connect() as conn:
        return conn.execute("DELETE FROM chunks WHERE source = %s", (source,)).rowcount


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Crude plural folding is enough for overlap scoring.
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS}


def _candidates(query: str, vector: list[float], model: str, limit: int = 20) -> list[Passage]:
    """Reciprocal rank fusion of a vector search and a keyword search."""
    columns = "id, source, title, section, page, content"
    terms = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOPWORDS]
    with connect() as conn:
        # The HNSW index is filtered by model after the scan, so scan a bit wider.
        conn.execute("SET LOCAL hnsw.ef_search = 100")
        rankings = [
            conn.execute(
                f"SELECT {columns} FROM chunks WHERE embedding_model = %s"
                " ORDER BY embedding <=> %s::vector LIMIT %s",
                (model, _vector(vector), limit),
            ).fetchall()
        ]
        if terms:  # OR the words: an AND query misses answers that phrase things differently
            rankings.append(
                conn.execute(
                    f"SELECT {columns} FROM chunks, to_tsquery('english', %s) q"
                    " WHERE embedding_model = %s AND tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s",
                    (" | ".join(terms), model, limit),
                ).fetchall()
            )
    fused: dict[int, Passage] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking):
            passage = fused.setdefault(row[0], Passage(*row))
            passage.score += 1 / (60 + rank)
    return sorted(fused.values(), key=lambda p: p.score, reverse=True)


def lexical_rerank(query: str, passages: list[Passage]) -> list[Passage]:
    """Blend the fused rank with how many query words the passage actually covers."""
    wanted = _terms(query)
    if not passages or not wanted:
        return passages
    top = max(p.score for p in passages)
    for p in passages:
        coverage = len(wanted & _terms(f"{p.title} {p.section} {p.content}")) / len(wanted)
        p.score = 0.5 * (p.score / top) + 0.5 * coverage
    return sorted(passages, key=lambda p: p.score, reverse=True)


def bedrock_rerank(query: str, passages: list[Passage], k: int, client=None) -> list[Passage]:
    s = get_settings()
    if client is None:
        import boto3

        client = boto3.client("bedrock-agent-runtime", region_name=s.aws_region)
    response = client.rerank(
        queries=[{"type": "TEXT", "textQuery": {"text": query}}],
        sources=[
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": f"{p.title}. {p.section}\n{p.content}"},
                },
            }
            for p in passages
        ],
        rerankingConfiguration={
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": s.bedrock_rerank_model_arn},
                "numberOfResults": min(k, len(passages)),
            },
        },
    )
    ranked = []
    for result in response["results"]:
        passage = passages[result["index"]]
        passage.score = result["relevanceScore"]
        ranked.append(passage)
    return ranked


def search(query: str, embedder, k: int = 4) -> list[Passage]:
    vector = embedder.embed([query], is_query=True)[0]
    passages = _candidates(query, vector, embedder.name)
    if not passages:
        return []
    if get_settings().reranker == "bedrock":
        return bedrock_rerank(query, passages[:20], k)
    return lexical_rerank(query, passages)[:k]
