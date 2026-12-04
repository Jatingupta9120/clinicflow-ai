"""Decides which specialists run and in what order."""

import re

from ..observability import Tracer, log
from .base import user_message

AGENTS = ("faq", "booking")

TOOL = {
    "name": "route",
    "description": "Hand the request to specialist agents, in the order they should run.",
    "schema": {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "agent": {"type": "string", "enum": list(AGENTS)},
                        "task": {"type": "string", "description": "The part of the request for this agent"},
                    },
                    "required": ["agent", "task"],
                },
            }
        },
        "required": ["steps"],
    },
}

SYSTEM = """You are the supervisor of a clinic assistant. Call route exactly once.
- faq: questions about the clinic: hours, location, services, prices, insurance, test preparation, policies.
- booking: free slots, booking, cancelling, rescheduling, the patient's own appointments, and short
  follow-ups to a booking conversation (a time, a day, a doctor's name).
- If the message needs both, list faq first, then booking, each with only its own part.
- Greetings, thanks or anything unrelated to the clinic: send an empty list of steps."""

BOOKING_WORDS = r"\b(book|booking|appointments?|slots?|cancel|reschedule|available|availability|schedule)\b"
INFO_WORDS = (
    r"\b(hours?|open|close[ds]?|timings?|where|address|location|park(ing)?|price|cost|fees?|charges?|"
    r"insurance|do you|can you do|offer|provide|test|vaccin\w*|fast(ing)?|policy|bring|reports?|pay(ment)?)\b"
)
SMALL_TALK = (
    r"^\W*(hi|hello|hey|namaste|thanks?|thank you|ok(ay)?|bye|good (morning|afternoon|evening))\b"
    r"[\w\s!.,]{0,20}$"
)


# Replies that only make sense as a continuation of a booking conversation.
FOLLOW_UP = (
    r"\d|\b(morning|afternoon|today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday)\b|"
    r"\bdr\b|^\W*(yes|yeah|haan|same|sure|ok)\b"
)


def heuristic(message: str, last_agents: list[str]) -> list[dict]:
    """Keyword routing, used when the model doesn't return a usable plan."""
    text = message.lower()
    if re.match(SMALL_TALK, text):
        return []
    wants_booking = bool(re.search(BOOKING_WORDS, text))
    wants_info = bool(re.search(INFO_WORDS, text))
    if not wants_booking and "booking" in last_agents and re.search(FOLLOW_UP, text):
        wants_booking = True
    steps = []
    if wants_info or not wants_booking:
        steps.append({"agent": "faq", "task": message})
    if wants_booking:
        steps.append({"agent": "booking", "task": message})
    return steps


def info_clause(message: str) -> str | None:
    """A part of the message that is clearly a question about the clinic and not about booking."""
    for clause in re.split(r"[?.;!]|,?\s+(?:and|also|aur)\s+|,", message):
        lowered = clause.lower()
        if re.search(INFO_WORDS, lowered) and not re.search(BOOKING_WORDS, lowered):
            return clause.strip()
    return None


def _clean(raw, message: str) -> list[dict] | None:
    if not isinstance(raw, list):
        return None
    steps: dict[str, str] = {}
    for step in raw:
        if not isinstance(step, dict) or step.get("agent") not in AGENTS:
            return None
        steps.setdefault(step["agent"], str(step.get("task") or message))
    return [{"agent": a, "task": steps[a]} for a in AGENTS if a in steps]


def plan(message: str, context: str, last_agents: list[str], llm, tracer: Tracer) -> list[dict]:
    steps = None
    try:
        response = tracer.converse(
            "supervisor",
            llm,
            system=SYSTEM,
            messages=[
                user_message(
                    f"{context}\n\nAgents used last turn: {', '.join(last_agents) or 'none'}\n"
                    f"Patient message: {message}"
                )
            ],
            tools=[TOOL],
        )
        if response.tool_uses:
            steps = _clean(response.tool_uses[0]["input"].get("steps"), message)
    except Exception as error:
        log("supervisor_error", error=str(error))
    source = "model"
    # Override an empty plan only when the message clearly asks for something.
    asks = re.search(f"{BOOKING_WORDS}|{INFO_WORDS}|\\?", message.lower())
    asks = asks and not re.match(SMALL_TALK, message.lower())
    continues = "booking" in last_agents and re.search(FOLLOW_UP, message.lower())
    if steps is None or (not steps and (asks or continues)):
        steps, source = heuristic(message, last_agents), "keywords"
    # Small models tend to drop the question half of "do you do X, and can I book it?".
    question = info_clause(message)
    if question and [s["agent"] for s in steps] == ["booking"] and re.search(BOOKING_WORDS, message.lower()):
        steps = [{"agent": "faq", "task": question}, *steps]
        source = f"{source}+keywords"
    # ...and to add booking to a pure question. Drop it when nothing in the message points to booking.
    if (
        [s["agent"] for s in steps] == ["faq", "booking"]
        and question
        and not re.search(f"{BOOKING_WORDS}|{FOLLOW_UP}", message.lower())
    ):
        steps, source = steps[:1], f"{source}+keywords"
    tracer.add("supervisor", "step", "route", agents=[s["agent"] for s in steps], source=source)
    return steps
