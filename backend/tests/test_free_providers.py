import io
import json
import urllib.error

import pytest

from app import llm
from app.embeddings import GeminiEmbedder
from app.llm import LLMError, OpenAICompatLLM


def reply(message):
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def test_tool_call_round_trip(monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": "b"}'}, "x": 1}
    sent = []
    answers = [reply({"content": None, "tool_calls": [call]}), reply({"content": "done"})]
    monkeypatch.setattr(llm, "post_with_key", lambda url, key, body, **_: sent.append(body) or answers.pop(0))
    model = OpenAICompatLLM("https://x/v1", "k", "m", 100)
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    first = model.converse(system="s", messages=messages)
    assert first.stop_reason == "tool_use" and first.tool_uses[0]["input"] == {"a": "b"}
    messages += [
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "c1", "content": [{"json": {"ok": 1}}]}}]},
    ]
    assert model.converse(system="s", messages=messages).text == "done"
    assert sent[1]["messages"][2]["tool_calls"] == [call]  # provider fields preserved
    assert sent[1]["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": '{"ok": 1}'}


def http_error(code, retry_after):
    return urllib.error.HTTPError("u", code, "m", {"retry-after": retry_after}, io.BytesIO(b"limit"))


def test_rate_limit_retries_once_then_gives_up(monkeypatch):
    waits = []

    def fail(*_, **__):
        raise http_error(429, "3")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(LLMError, match="429"):
        llm.post_with_key("https://x", "k", {}, 1, sleep=waits.append)
    assert waits == [3.0]


def test_long_rate_limit_fails_without_waiting(monkeypatch):
    def fail(*_, **__):
        raise http_error(429, "3600")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(LLMError):
        llm.post_with_key("https://x", "k", {}, 1, sleep=lambda _: pytest.fail("slept"))


def test_gemini_vectors_are_normalised_and_ordered(monkeypatch):
    rows = [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 4.0]}]
    monkeypatch.setattr(
        "app.embeddings.post_with_key", lambda *a, **k: json.loads(json.dumps({"data": rows}))
    )
    assert GeminiEmbedder("k", "m").embed(["a", "b"]) == [[0.6, 0.8], [0.0, 1.0]]


def test_missing_key_fails_clearly():
    with pytest.raises(ValueError, match="API key"):
        OpenAICompatLLM("https://x", "", "m", 10)


def test_lenticular_citations_become_square_brackets():
    from app.agents.faq import square_brackets

    assert (
        square_brackets("Open 8 to 2【1】. Closed Sunday【2†L1-L3】.") == "Open 8 to 2[1]. Closed Sunday[2]."
    )
