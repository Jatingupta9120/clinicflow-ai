"""Structured logs, CloudWatch metrics (Embedded Metric Format) and the per-request trace.

EMF means a metric is just a JSON log line: CloudWatch extracts it from the log group,
so the task needs no extra IAM permission and no metrics client.
"""

import json
import logging
import sys
import time
from contextlib import contextmanager

logger = logging.getLogger("clinicflow")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

NAMESPACE = "ClinicFlow"
UNITS = {"LatencyMs": "Milliseconds"}


def log(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str))


def emit_metrics(service: str, metrics: dict, **fields) -> None:
    log(
        "metrics",
        _aws={
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": NAMESPACE,
                    "Dimensions": [["Service"]],
                    "Metrics": [{"Name": n, "Unit": UNITS.get(n, "Count")} for n in metrics],
                }
            ],
        },
        Service=service,
        **metrics,
        **fields,
    )


class Tracer:
    """Records which agents ran and which tools they called. The UI side panel renders this."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0
        self.tool_errors = 0

    def add(self, agent: str, kind: str, name: str, **detail) -> None:
        self.events.append({"agent": agent, "kind": kind, "name": name, **detail})

    def converse(self, agent: str, llm, **kwargs):
        start = time.perf_counter()
        response = llm.converse(**kwargs)
        self.llm_calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.add(
            agent,
            "llm",
            response.stop_reason,
            ms=round((time.perf_counter() - start) * 1000),
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
        return response

    @contextmanager
    def tool(self, agent: str, name: str, tool_input: dict):
        """Time a tool call. The body sets `record["output"]`; exceptions are recorded and re-raised."""
        record: dict = {"input": tool_input, "ok": True}
        start = time.perf_counter()
        try:
            yield record
        except Exception as error:
            record.update(ok=False, output=str(error))
            raise
        finally:
            if not record["ok"]:
                self.tool_errors += 1
            record["ms"] = round((time.perf_counter() - start) * 1000)
            self.add(agent, "tool", name, **record)
