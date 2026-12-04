"""One interface for the model. Messages use the Bedrock Converse shape everywhere.

BedrockLLM is what runs in AWS. OllamaLLM translates the same shape so the whole app
can be developed and demoed on a laptop with no AWS account.
"""

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from .config import get_settings


@dataclass
class LLMResponse:
    content: list[dict]  # Converse content blocks, to be appended to history unchanged
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if "text" in b).strip()

    @property
    def tool_uses(self) -> list[dict]:
        return [b["toolUse"] for b in self.content if "toolUse" in b]


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def converse(
        self, *, system: str, messages: list[dict], tools: list[dict] | None = None
    ) -> LLMResponse: ...


class BedrockLLM:
    def __init__(self, model_id: str, region: str, max_tokens: int, client=None):
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(retries={"max_attempts": 4, "mode": "adaptive"}, read_timeout=60),
            )
        self.client, self.model_id, self.max_tokens = client, model_id, max_tokens

    def converse(self, *, system, messages, tools=None) -> LLMResponse:
        # No temperature/top_p and no forced toolChoice: newer Claude models reject them,
        # so leaving them out keeps the model id a one-line swap.
        request: dict = {
            "modelId": self.model_id,
            "system": [{"text": system}],
            "messages": messages,
            "inferenceConfig": {"maxTokens": self.max_tokens},
        }
        if tools:
            request["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": t["name"],
                            "description": t["description"],
                            "inputSchema": {"json": t["schema"]},
                        }
                    }
                    for t in tools
                ]
            }
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self.client.converse(**request)
        except (BotoCoreError, ClientError) as error:  # throttling, access denied, bad model id
            raise LLMError(f"Bedrock request failed: {error}") from error
        stop = response["stopReason"]
        if stop in ("content_filtered", "guardrail_intervened", "refusal"):
            raise LLMError(f"model declined to answer ({stop})")
        usage = response.get("usage", {})
        return LLMResponse(
            response["output"]["message"]["content"],
            stop,
            usage.get("inputTokens", 0),
            usage.get("outputTokens", 0),
        )


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class OllamaLLM:
    def __init__(self, url: str, model: str, max_tokens: int):
        self.url, self.model, self.max_tokens = url.rstrip("/"), model, max_tokens

    @staticmethod
    def to_ollama(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        names: dict[str, str] = {}
        for message in messages:
            text = "".join(b["text"] for b in message["content"] if "text" in b)
            calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
            results = [b["toolResult"] for b in message["content"] if "toolResult" in b]
            if calls:
                names.update({c["toolUseId"]: c["name"] for c in calls})
                out.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "tool_calls": [
                            {"function": {"name": c["name"], "arguments": c["input"]}} for c in calls
                        ],
                    }
                )
            elif results:
                for result in results:
                    body = result["content"][0]
                    out.append(
                        {
                            "role": "tool",
                            "tool_name": names.get(result["toolUseId"], ""),
                            "content": body.get("text") or json.dumps(body.get("json")),
                        }
                    )
            else:
                out.append({"role": message["role"], "content": text})
        return out

    def converse(self, *, system, messages, tools=None) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "messages": self.to_ollama(system, messages),
            "stream": False,
            "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": self.max_tokens},
        }
        if self.model.startswith("qwen"):
            payload["think"] = False
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["schema"],
                    },
                }
                for t in tools
            ]
        try:
            data = _post_json(f"{self.url}/api/chat", payload, timeout=180)
        except OSError as error:
            raise LLMError(f"Ollama request failed: {error}") from error
        message = data.get("message", {})
        content: list[dict] = []
        if message.get("content"):
            content.append({"text": message["content"]})
        for call in message.get("tool_calls") or []:
            content.append(
                {
                    "toolUse": {
                        "toolUseId": f"tool_{uuid.uuid4().hex[:10]}",
                        "name": call["function"]["name"],
                        "input": call["function"].get("arguments") or {},
                    }
                }
            )
        return LLMResponse(
            content or [{"text": ""}],
            "tool_use" if message.get("tool_calls") else "end_turn",
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
        )


GROQ_URL = "https://api.groq.com/openai/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def post_with_key(url: str, key: str, payload: dict, timeout: float, sleep=time.sleep) -> dict:
    """POST to a hosted API. Free tiers rate-limit often, so wait briefly and try once more."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "User-Agent": "clinicflow/1.0",
    }
    for attempt in (1, 2):
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            retry_after = error.headers.get("retry-after", "") if error.headers else ""
            wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 2.0
            if error.code in (429, 503) and attempt == 1 and wait <= 10:
                sleep(wait)
                continue
            detail = error.read().decode(errors="replace")[:300]
            raise LLMError(f"HTTP {error.code} from model API: {detail}") from error
        except (OSError, ValueError) as error:
            raise LLMError(f"model API request failed: {error}") from error
    raise LLMError("model API request failed")  # unreachable; keeps the return type honest


class OpenAICompatLLM:
    """Groq, Gemini and anything else that speaks /chat/completions."""

    def __init__(self, base_url: str, key: str, model: str, max_tokens: int):
        if not key or not model:
            raise ValueError("This LLM_PROVIDER needs an API key and a model id.")
        self.url, self.key = f"{base_url}/chat/completions", key
        self.model, self.max_tokens = model, max_tokens

    @staticmethod
    def to_openai(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for message in messages:
            text = "".join(b["text"] for b in message["content"] if "text" in b)
            calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
            results = [b["toolResult"] for b in message["content"] if "toolResult" in b]
            if calls:
                # Echo the provider's own object when we have it: it may carry extra fields.
                raw = [
                    c.get("raw")
                    or {
                        "id": c["toolUseId"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["input"])},
                    }
                    for c in calls
                ]
                out.append({"role": "assistant", "content": text or None, "tool_calls": raw})
            elif results:
                for result in results:
                    body = result["content"][0]
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": result["toolUseId"],
                            "content": body.get("text") or json.dumps(body.get("json")),
                        }
                    )
            else:
                out.append({"role": message["role"], "content": text})
        return out

    def converse(self, *, system, messages, tools=None) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "messages": self.to_openai(system, messages),
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["schema"],
                    },
                }
                for t in tools
            ]
        data = post_with_key(self.url, self.key, payload, timeout=25)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("model API returned no answer") from error
        content: list[dict] = [{"text": message["content"]}] if message.get("content") else []
        calls = message.get("tool_calls") or []
        for call in calls:
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
            except ValueError:
                arguments = {}  # the tool's validation then tells the model what is missing
            content.append(
                {
                    "toolUse": {
                        "toolUseId": call["id"],
                        "name": call["function"]["name"],
                        "input": arguments if isinstance(arguments, dict) else {},
                        "raw": call,
                    }
                }
            )
        usage = data.get("usage") or {}
        return LLMResponse(
            content or [{"text": ""}],
            "tool_use" if calls else "end_turn",
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    if s.llm_provider == "bedrock":
        return BedrockLLM(s.bedrock_model_id, s.aws_region, s.max_tokens)
    if s.llm_provider == "ollama":
        # A small local model sometimes rambles; every answer here is short, so cap it.
        return OllamaLLM(s.ollama_url, s.ollama_model, min(s.max_tokens, 512))
    if s.llm_provider == "groq":
        return OpenAICompatLLM(GROQ_URL, s.groq_api_key, s.groq_model, s.max_tokens)
    if s.llm_provider == "gemini":
        return OpenAICompatLLM(GEMINI_URL, s.gemini_api_key, s.gemini_model, s.max_tokens)
    raise ValueError(f"Unknown LLM_PROVIDER: {s.llm_provider}")
