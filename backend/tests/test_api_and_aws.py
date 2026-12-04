"""HTTP routes, and the exact request shapes sent to AWS (validated by botocore's own models)."""

import io
import json

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber
from conftest import ScriptedLLM, call
from fastapi.testclient import TestClient

from app import auth, rag, service
from app.config import get_settings
from app.embeddings import DIMENSIONS, BedrockEmbedder
from app.llm import BedrockLLM, LLMError, OllamaLLM
from app.main import app, limiter
from app.tools import booking


@pytest.fixture
def client():
    limiter.hits.clear()
    return TestClient(app)


def headers(patient):
    return {"x-patient-id": patient["patient_id"], "x-patient-token": patient["token"]}


def test_patient_tokens_are_required(client):
    alice = client.post("/api/patients").json()
    assert client.get("/api/me", headers=headers(alice)).status_code == 200
    forged = {**alice, "patient_id": "pat_someoneelse"}
    assert client.get("/api/me", headers=headers(forged)).status_code == 401
    assert client.post("/api/chat", json={"session_id": "a" * 12, "message": "hi"}).status_code == 401


def test_chat_route(client, monkeypatch):
    llm = ScriptedLLM(call("report_assessment", category="ok"), call("route", steps=[]))
    monkeypatch.setattr(service, "get_llm", lambda: llm)
    alice = client.post("/api/patients").json()
    body = {"session_id": "session-api-1", "message": "hello"}
    response = client.post("/api/chat", json=body, headers=headers(alice))
    assert response.status_code == 200 and "assistant" in response.json()["reply"]
    bob = client.post("/api/patients").json()
    assert client.post("/api/chat", json=body, headers=headers(bob)).status_code == 403


def test_input_limits(client):
    alice = client.post("/api/patients").json()
    for body in (
        {"session_id": "short", "message": "hi"},
        {"session_id": "a" * 12, "message": ""},
        {"session_id": "a" * 12, "message": "x" * 2001},
    ):
        assert client.post("/api/chat", json=body, headers=headers(alice)).status_code == 422


def new_patient_statuses(client, header):
    limit = get_settings().rate_limit_per_minute
    return [
        client.post("/api/patients", headers={header: f"1.1.1.{i}"}).status_code for i in range(limit + 1)
    ]


def test_rate_limit_cannot_be_dodged_with_forwarding_headers(client):
    assert new_patient_statuses(client, "x-forwarded-for")[-1] == 429


def test_rate_limit_uses_the_trusted_proxy_header(client, monkeypatch):
    monkeypatch.setenv("CLIENT_IP_HEADER", "x-real-ip")
    get_settings.cache_clear()
    assert set(new_patient_statuses(client, "x-real-ip")) == {200}


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "demo-key")
    get_settings.cache_clear()
    assert client.post("/api/patients").status_code == 401
    assert client.post("/api/patients", headers={"x-api-key": "demo-key"}).status_code == 200


def test_secret_is_mandatory_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="APP_SECRET"):
        auth.sign("p")


def runtime():
    return boto3.client("bedrock-runtime", region_name="us-east-1")


def converse_response(content, stop):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15},
        "metrics": {"latencyMs": 5},
    }


def test_bedrock_converse_tool_round_trip():
    client = runtime()
    tool_use = {"toolUse": {"toolUseId": "t1", "name": "check_availability", "input": {"doctor": "lab"}}}
    expected = {
        "modelId": "model-x",
        "system": [{"text": "sys"}],
        "messages": ANY,
        "inferenceConfig": {"maxTokens": 100},
        "toolConfig": ANY,
    }
    with Stubber(client) as stub:
        stub.add_response("converse", converse_response([tool_use], "tool_use"), expected)
        stub.add_response("converse", converse_response([{"text": "done"}], "end_turn"), expected)
        llm = BedrockLLM("model-x", "us-east-1", 100, client=client)
        messages = [{"role": "user", "content": [{"text": "slots?"}]}]
        first = llm.converse(system="sys", messages=messages, tools=booking.tool_specs())
        assert first.tool_uses[0]["name"] == "check_availability" and first.input_tokens == 12
        messages += [
            {"role": "assistant", "content": first.content},
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": "t1", "content": [{"text": "{}"}], "status": "error"}}
                ],
            },
        ]
        assert llm.converse(system="sys", messages=messages, tools=booking.tool_specs()).text == "done"
        stub.assert_no_pending_responses()


def test_bedrock_refusal_is_an_error():
    client = runtime()
    with Stubber(client) as stub:
        stub.add_response("converse", converse_response([{"text": ""}], "content_filtered"))
        with pytest.raises(LLMError):
            BedrockLLM("m", "us-east-1", 10, client=client).converse(
                system="s", messages=[{"role": "user", "content": [{"text": "x"}]}]
            )


def test_titan_embedding_request():
    client = runtime()
    payload = json.dumps({"embedding": [0.1] * DIMENSIONS}).encode()
    with Stubber(client) as stub:
        stub.add_response(
            "invoke_model",
            {"body": StreamingBody(io.BytesIO(payload), len(payload)), "contentType": "application/json"},
            {
                "modelId": "amazon.titan-embed-text-v2:0",
                "body": json.dumps({"inputText": "hi", "dimensions": 1024, "normalize": True}),
            },
        )
        vectors = BedrockEmbedder("amazon.titan-embed-text-v2:0", "us-east-1", client).embed(["hi"])
    assert len(vectors[0]) == DIMENSIONS


def test_bedrock_rerank_request(monkeypatch):
    monkeypatch.setenv(
        "BEDROCK_RERANK_MODEL_ARN", "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"
    )
    get_settings.cache_clear()
    client = boto3.client("bedrock-agent-runtime", region_name="us-west-2")
    passages = [rag.Passage(i, "s", "t", "", None, f"c{i}") for i in range(3)]
    with Stubber(client) as stub:
        stub.add_response("rerank", {"results": [{"index": 2, "relevanceScore": 0.9}]})
        ranked = rag.bedrock_rerank("q", passages, 4, client=client)
    assert [p.id for p in ranked] == [2]


def test_ollama_translation_keeps_tool_pairs():
    messages = [
        {"role": "user", "content": [{"text": "q"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "1", "name": "f", "input": {"a": 1}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "1", "content": [{"text": "r"}]}}]},
    ]
    out = OllamaLLM.to_ollama("sys", messages)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[3] == {"role": "tool", "tool_name": "f", "content": "r"}


def test_bedrock_service_errors_become_llm_errors():
    client = runtime()
    with Stubber(client) as stub:
        stub.add_client_error("converse", "AccessDeniedException", "no model access")
        with pytest.raises(LLMError, match="no model access"):
            BedrockLLM("m", "us-east-1", 10, client=client).converse(
                system="s", messages=[{"role": "user", "content": [{"text": "x"}]}]
            )
