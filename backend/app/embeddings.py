import hashlib
import json
import math
import re
from functools import lru_cache

from .config import get_settings
from .llm import GEMINI_URL, _post_json, post_with_key

DIMENSIONS = 1024


class BedrockEmbedder:
    def __init__(self, model_id: str, region: str, client=None):
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(retries={"max_attempts": 6, "mode": "adaptive"}),
            )
        self.client, self.name = client, model_id

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:  # Titan v2 takes one input per call
            response = self.client.invoke_model(
                modelId=self.name,
                body=json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
            )
            vectors.append(json.loads(response["body"].read())["embedding"])
        return vectors


class OllamaEmbedder:
    def __init__(self, url: str, model: str):
        self.url, self.name = url.rstrip("/"), model

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if is_query and self.name.startswith("mxbai"):
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        data = _post_json(f"{self.url}/api/embed", {"model": self.name, "input": texts}, timeout=180)
        return data["embeddings"]


class GeminiEmbedder:
    def __init__(self, key: str, model: str):
        if not key:
            raise ValueError("EMBEDDING_PROVIDER=gemini needs GEMINI_API_KEY.")
        self.key, self.name = key, model

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 50):
            payload = {"model": self.name, "input": texts[start : start + 50], "dimensions": DIMENSIONS}
            data = post_with_key(f"{GEMINI_URL}/embeddings", self.key, payload, timeout=60)
            for row in sorted(data["data"], key=lambda r: r.get("index", 0)):
                # Shortened Gemini vectors are not unit length, so normalise them.
                norm = math.sqrt(sum(v * v for v in row["embedding"])) or 1.0
                vectors.append([v / norm for v in row["embedding"]])
        return vectors


class HashEmbedder:
    """Deterministic bag-of-words vectors. Only for tests: no model, no network."""

    name = "hash"

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


@lru_cache
def get_embedder():
    s = get_settings()
    if s.embedding_provider == "bedrock":
        return BedrockEmbedder(s.bedrock_embedding_model_id, s.aws_region)
    if s.embedding_provider == "ollama":
        return OllamaEmbedder(s.ollama_url, s.ollama_embedding_model)
    if s.embedding_provider == "gemini":
        return GeminiEmbedder(s.gemini_api_key, s.gemini_embedding_model)
    if s.embedding_provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {s.embedding_provider}")
