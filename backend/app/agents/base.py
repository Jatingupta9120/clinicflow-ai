"""The tool-use loop shared by the specialists."""

import json

from ..observability import Tracer

MAX_STEPS = 6


def user_message(text: str) -> dict:
    return {"role": "user", "content": [{"text": text}]}


def tool_result(tool_use_id: str, body: dict, ok: bool = True) -> dict:
    result = {"toolUseId": tool_use_id, "content": [{"text": json.dumps(body, default=str)}]}
    if not ok:
        result["status"] = "error"
    return {"toolResult": result}


def tool_loop(agent: str, llm, tracer: Tracer, system: str, messages: list[dict], tools: list[dict], run):
    """Call the model until it answers in text.

    `run(name, input) -> (body, stop)` executes a tool. Errors go back to the model so it can
    correct itself; `stop=True` ends the loop early (used when we need the patient to confirm).
    Returns (text, messages, stopped_body).
    """
    for _ in range(MAX_STEPS):
        response = tracer.converse(agent, llm, system=system, messages=messages, tools=tools)
        # Append the assistant turn untouched: some models require it back byte for byte.
        messages.append({"role": "assistant", "content": response.content})
        if not response.tool_uses:
            return response.text, messages, None
        results, stopped = [], None
        for call in response.tool_uses:
            if stopped:
                results.append(tool_result(call["toolUseId"], {"error": "skipped"}, ok=False))
                continue
            try:
                with tracer.tool(agent, call["name"], call["input"]) as record:
                    body, stop = run(call["name"], call["input"])
                    record["output"] = body
                results.append(tool_result(call["toolUseId"], body))
                stopped = body if stop else None
            except ValueError as error:  # bad input: let the model retry
                results.append(tool_result(call["toolUseId"], {"error": str(error)}, ok=False))
        if stopped:
            return "", messages, stopped
        messages.append({"role": "user", "content": results})
    return "", messages, None
