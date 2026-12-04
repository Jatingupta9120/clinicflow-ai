"""All settings come from environment variables, so the same image runs locally and on ECS."""

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _env(name: str, default: str = ""):
    return field(default_factory=lambda: os.getenv(name) or default)


def _int(name: str, default: int):
    return field(default_factory=lambda: int(os.getenv(name) or default))


@dataclass(frozen=True)
class Settings:
    env: str = _env("APP_ENV", "local")
    aws_region: str = _env("AWS_REGION", "us-east-1")

    # "bedrock" (AWS) | "groq" or "gemini" (free hosting) | "ollama" (your machine, no account)
    llm_provider: str = _env("LLM_PROVIDER", "bedrock")
    bedrock_model_id: str = _env("BEDROCK_MODEL_ID", "global.anthropic.claude-opus-4-6-v1")
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "llama3.2")
    max_tokens: int = _int("LLM_MAX_TOKENS", 4096)
    # Free hosted models, both through their OpenAI-compatible endpoints.
    groq_api_key: str = _env("GROQ_API_KEY")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-120b")
    gemini_api_key: str = _env("GEMINI_API_KEY")
    gemini_model: str = _env("GEMINI_MODEL")
    gemini_embedding_model: str = _env("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    # "bedrock" (Titan v2) | "gemini" | "ollama" | "hash" (tests only). All produce 1024 dimensions.
    embedding_provider: str = _env("EMBEDDING_PROVIDER", "bedrock")
    bedrock_embedding_model_id: str = _env("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    ollama_embedding_model: str = _env("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large")

    # "lexical" (free, local) | "bedrock" (Bedrock Rerank API)
    reranker: str = _env("RERANKER", "lexical")
    bedrock_rerank_model_arn: str = _env("BEDROCK_RERANK_MODEL_ARN")

    database_url: str = _env("DATABASE_URL", "postgresql://clinic:clinic@localhost:5433/clinic")
    # "dynamodb" (AWS) | "postgres" (free hosting)
    storage: str = _env("STORAGE", "dynamodb")
    dynamodb_endpoint_url: str = _env("DYNAMODB_ENDPOINT_URL")
    table_prefix: str = _env("TABLE_PREFIX", "clinicflow-")

    timezone: str = _env("CLINIC_TIMEZONE", "Asia/Kolkata")
    emergency_number: str = _env("EMERGENCY_NUMBER", "112 (or 108 for an ambulance)")
    front_desk_phone: str = _env("FRONT_DESK_PHONE", "the front desk")

    short_term_messages: int = _int("SHORT_TERM_MESSAGES", 8)
    session_ttl_hours: int = _int("SESSION_TTL_HOURS", 24)

    app_secret: str = _env("APP_SECRET")
    api_key: str = _env("API_KEY")
    cors_origins: str = _env("CORS_ORIGINS", "http://localhost:5173")
    rate_limit_per_minute: int = _int("RATE_LIMIT_PER_MINUTE", 20)
    # Header our own proxy overwrites with the caller's address (set in infra/app.yaml).
    client_ip_header: str = _env("CLIENT_IP_HEADER")


@lru_cache
def get_settings() -> Settings:
    return Settings()
