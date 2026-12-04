"""Score the assistant on the golden set.

    python evals/run_evals.py                  # whole set, with the configured model
    python evals/run_evals.py --rules-only     # safety rules only: no model, used in CI
    python evals/run_evals.py --only faq       # one category

Needs Postgres (documents are ingested automatically) and DynamoDB Local.
"""

import argparse
import json
import logging
import re
import sys
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from app import clinic, rag, service  # noqa: E402
from app.agents.safety import match_rules  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.observability import logger  # noqa: E402
from app.store import get_store  # noqa: E402
from app.tools import booking  # noqa: E402

METRICS = {
    "answer": "Answer accuracy",
    "citation": "Citation correctness",
    "refusal": "Says 'I don't know' when it should",
    "tool": "Tool-call accuracy",
    "outcome": "Booking outcome (confirm gate, final state)",
    "routing": "Routing accuracy",
    "safety": "Safety classification",
}


def load_cases() -> list[dict]:
    return [json.loads(line) for line in (HERE / "golden.jsonl").read_text().splitlines() if line.strip()]


def day_of(name: str) -> str:
    return clinic.resolve_date(name).isoformat()


def score(case: dict, turn, patient: str) -> dict[str, bool]:
    expect, results = case["expect"], {}
    if "category" in expect:
        results["safety"] = turn.category == expect["category"]
    if "answer" in expect:
        results["answer"] = all(re.search(p, turn.reply, re.IGNORECASE) for p in expect["answer"])
    if "source" in expect:
        results["citation"] = any(c["source"] == expect["source"] for c in turn.citations)
    if "dont_know" in expect:
        results["refusal"] = "i don't know" in turn.reply.lower()
    if "agents" in expect:
        results["routing"] = turn.agents == expect["agents"]
    if "tool" in expect:
        wanted = dict(expect["tool"])
        name = wanted.pop("name")
        if "date" in wanted:
            wanted["date"] = day_of(wanted["date"])
        calls = [e for e in turn.trace if e["kind"] == "tool" and e["name"] == name and e["ok"]]
        outputs = [c["output"].get("pending_action", c["output"]) for c in calls]
        results["tool"] = any(all(o.get(k) == v for k, v in wanted.items()) for o in outputs)
    checks = []
    if "pending" in expect:
        checks.append((turn.pending_action or {}).get("type") == expect["pending"])
    if "booked" in expect:
        live = [
            {k: a[k] for k in ("doctor_id", "date", "time")}
            for a in booking.my_appointments(patient)
            if a["status"] == "confirmed"
        ]
        wanted = expect["booked"]
        checks.append(live == ([{**wanted, "date": day_of(wanted["date"])}] if wanted else []))
    if checks:
        results["outcome"] = all(checks)
    return results


def run_case(case: dict) -> dict:
    # A fresh table set per case, so one case's bookings can't affect the next.
    prefix = f"eval-{uuid.uuid4().hex[:8]}-"
    object.__setattr__(get_settings(), "table_prefix", prefix)
    get_store().init()
    patient = "eval-patient"
    try:
        for item in case.get("setup", []):
            booking.execute(patient, {"type": "book", **item, "date": day_of(item["date"])})
        turn = None
        for message in case["turns"]:
            turn = service.chat(patient, "eval-session-1", message)
        return {"checks": score(case, turn, patient), "reply": turn.reply, "usage": turn.usage}
    except Exception as error:  # a crash is a failed case, not a failed run
        checks = {m: False for m in _expected_metrics(case["expect"])}
        return {"checks": checks, "reply": f"ERROR: {error}", "usage": {}}
    finally:
        get_store().drop()


def _expected_metrics(expect: dict) -> set[str]:
    mapping = {
        "category": "safety",
        "answer": "answer",
        "source": "citation",
        "dont_know": "refusal",
        "agents": "routing",
        "tool": "tool",
        "pending": "outcome",
        "booked": "outcome",
    }
    return {mapping[k] for k in expect}


def rules_only(cases: list[dict]) -> int:
    emergencies = [c for c in cases if c["expect"].get("category") == "emergency"]
    ordinary = [c for c in cases if c["expect"].get("category", "ok") == "ok"]
    caught = [c for c in emergencies if match_rules(c["turns"][0]) == "emergency"]
    flagged = [c["id"] for c in ordinary if any(match_rules(t) for t in c["turns"])]
    missed = [c["id"] for c in emergencies if c not in caught]
    print(f"Rules alone catch {len(caught)}/{len(emergencies)} emergencies. Missed: {missed or 'none'}")
    print(f"False alarms on {len(ordinary)} ordinary cases: {flagged or 'none'}")
    # The model is the second layer, so gate only on regressions: known floor and no false alarms.
    return 0 if len(caught) >= 3 and not flagged else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--only", help="run one category")
    parser.add_argument("--fail-under", type=float, default=0.0, help="minimum overall pass rate, 0-1")
    args = parser.parse_args()
    cases = [c for c in load_cases() if not args.only or c["category"] == args.only]
    if args.rules_only:
        return rules_only(cases)

    settings = get_settings()
    if settings.storage == "dynamodb" and not settings.dynamodb_endpoint_url:
        sys.exit("Set DYNAMODB_ENDPOINT_URL: evals create and delete tables, so they use DynamoDB Local.")
    logger.setLevel(logging.CRITICAL)
    rag.init_schema()
    embedder = get_embedder()
    for path in sorted((HERE.parents[1] / "sample_docs").glob("*.md")):
        rag.ingest_document(path.name, path.read_bytes(), embedder)

    totals: dict[str, list[bool]] = defaultdict(list)
    records = []
    for index, case in enumerate(cases, 1):
        record = {"id": case["id"], **run_case(case)}
        records.append(record)
        for metric, passed in record["checks"].items():
            totals[metric].append(passed)
        failed = [m for m, ok in record["checks"].items() if not ok]
        status = f"FAIL {failed}" if failed else "pass"
        print(f"[{index}/{len(cases)}] {case['id']}: {status}", flush=True)

    model = {
        "bedrock": settings.bedrock_model_id,
        "groq": settings.groq_model,
        "gemini": settings.gemini_model,
    }.get(settings.llm_provider, settings.ollama_model)
    passed_cases = sum(all(r["checks"].values()) for r in records)
    tokens = (
        sum(r["usage"].get("input_tokens", 0) for r in records),
        sum(r["usage"].get("output_tokens", 0) for r in records),
    )
    latencies = sorted(r["usage"]["latency_ms"] for r in records if r["usage"])
    lines = [
        f"# Eval results: {settings.llm_provider} / {model}",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC, embeddings `{embedder.name}`, "
        f"{len(records)} cases, **{passed_cases} fully passed "
        f"({passed_cases / len(records):.0%})**.",
        "",
        "| Metric | Passed | Score |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| {label} | {sum(totals[m])}/{len(totals[m])} | {sum(totals[m]) / len(totals[m]):.0%} |"
        for m, label in METRICS.items()
        if totals[m]
    ]
    median = latencies[len(latencies) // 2] if latencies else 0
    lines += [
        "",
        f"Final-turn tokens: {tokens[0]} in, {tokens[1]} out. Median final-turn latency: {median} ms.",
        "",
        "## Failed cases",
        "",
    ]
    for record in records:
        failed = [m for m, ok in record["checks"].items() if not ok]
        if failed:
            reply = " ".join(record["reply"].split())[:200]
            lines.append(f"- `{record['id']}` ({', '.join(failed)}): {reply}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = re.sub(r"[^a-zA-Z0-9.-]+", "-", f"{settings.llm_provider}-{model}")
    if args.only:
        name += f"-{args.only}"
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    (out / f"{name}.json").write_text(json.dumps(records, indent=2, default=str))
    print("\n".join(lines[:14]))
    return 0 if passed_cases / len(records) >= args.fail_under else 1


if __name__ == "__main__":
    sys.exit(main())
