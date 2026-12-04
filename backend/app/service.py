"""One chat turn, shared by the API, the terminal chat and the evals."""

import time
from dataclasses import dataclass

from .embeddings import get_embedder
from .graph import build_graph
from .llm import get_llm
from .observability import Tracer, emit_metrics, log


@dataclass
class Turn:
    reply: str
    agents: list[str]
    category: str
    citations: list[dict]
    pending_action: dict | None
    trace: list[dict]
    usage: dict


def chat(patient_id: str, session_id: str, message: str, llm=None, embedder=None) -> Turn:
    tracer = Tracer()
    start = time.perf_counter()
    failed = 1
    try:
        graph = build_graph(llm or get_llm(), embedder or get_embedder(), tracer)
        state = graph.invoke({"patient_id": patient_id, "session_id": session_id, "message": message})
        failed = 0
    finally:
        latency = round((time.perf_counter() - start) * 1000)
        emit_metrics(
            "backend",
            {
                "Requests": 1,
                "RequestErrors": failed,
                "LatencyMs": latency,
                "ToolErrors": tracer.tool_errors,
                "InputTokens": tracer.input_tokens,
                "OutputTokens": tracer.output_tokens,
            },
            session_id=session_id,
        )
    # Log the route and timings, never the patient's words.
    log("turn", session_id=session_id, agents=state["agents"], category=state["category"], ms=latency)
    return Turn(
        reply="\n\n".join(state["replies"]),
        agents=state["agents"],
        category=state["category"],
        citations=state.get("citations", []),
        pending_action=state.get("pending"),
        trace=tracer.events,
        usage={
            "llm_calls": tracer.llm_calls,
            "input_tokens": tracer.input_tokens,
            "output_tokens": tracer.output_tokens,
            "latency_ms": latency,
        },
    )
