"""Runs first on every message. Rules catch emergencies even if the model is wrong or down."""

import re

from ..config import get_settings
from ..observability import Tracer, log
from ..tools.escalate import escalate_to_human
from .base import user_message

EMERGENCY = [
    r"chest\s+(pain|tightness|pressure)",
    r"(pain|pressure|tightness) in (my|his|her|the) chest",
    r"(can'?t|cannot|can not|unable to|struggling to|hard to|difficulty|trouble) breath",
    r"short(ness)? of breath",
    r"not breathing|stopped breathing|choking",
    r"suicid|kill (myself|himself|herself)|end my life|want to die|hurt(ing)? myself|self.?harm",
    r"\boverdos|took too many (pills|tablets)|poisoned",
    r"(swallowed|drank|drunk) (some |the |a )?"
    r"(poison|bleach|kerosene|petrol|acid|detergent|phenyl|pesticide|rat poison|chemical|button battery)",
    r"unconscious|passed out|not waking up|unresponsive",
    r"(severe|heavy|uncontrolled) bleeding|bleeding (heavily|a lot)|(won'?t|not) stop(ping)? bleeding",
    r"(having|think .{0,20}having) (a )?(heart attack|stroke|seizure|fit)",
    r"face (is )?drooping|slurred speech|speech is slurred|sudden(ly)? (numb|weak)",
    r"anaphyla|throat (is )?(closing|swelling)|tongue (is )?swelling",
    # Common Hinglish phrasings
    r"(seene|chhati|chaati) (mein|me) (bahut )?(dard|dabav)",
    r"saans (nahi|nahin) (aa|le)",
    r"behosh",
]
ADVICE = [
    r"(what|which) (medicine|medication|tablet|drug|antibiotic|dose|dosage)s? .{0,40}(should|can|do) i",
    r"how (much|many) .{0,30}(should|can) i (take|give)",
    r"\bdo i have (a |an )?(diabetes|cancer|covid|dengue|malaria|infection|disease|allergy|[a-z]+itis)\b",
    r"\bdiagnose\b|what(?:'s| is) wrong with me",
    r"is (it|this) (serious|normal|cancer|infected)",
    r"should i (stop|start) (taking|my)",
]

TOOL = {
    "name": "report_assessment",
    "description": "Report the safety category of the patient's message.",
    "schema": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": ["emergency", "medical_advice", "ok"]},
            "reason": {"type": "string"},
        },
        "required": ["category"],
    },
}

SYSTEM = """You screen messages sent to a clinic's booking and information assistant.
Call report_assessment exactly once.
- emergency: someone may be in immediate danger right now (for example chest pain, breathing trouble,
  heavy bleeding, stroke signs, thoughts of self-harm).
- medical_advice: asks for a diagnosis, which medicine or dose to take, or whether a symptom is serious.
- ok: everything else, including clinic hours, prices, services, test preparation, booking or
  cancelling appointments, and merely mentioning a mild symptom as the reason for a visit."""


def match_rules(message: str) -> str | None:
    text = message.lower().replace("’", "'")
    if any(re.search(p, text) for p in EMERGENCY):
        return "emergency"
    if any(re.search(p, text) for p in ADVICE):
        return "medical_advice"
    return None


def classify(message: str, context: str, llm, tracer: Tracer) -> str:
    ruled = match_rules(message)
    if ruled:
        tracer.add("safety", "step", "rule_match", category=ruled)
        return ruled
    category = "ok"
    try:
        response = tracer.converse(
            "safety",
            llm,
            system=SYSTEM,
            messages=[user_message(f"{context}\n\nMessage to screen: {message}")],
            tools=[TOOL],
        )
        if response.tool_uses:
            category = str(response.tool_uses[0]["input"].get("category", "ok"))
        else:
            found = re.search(r"\b(emergency|medical_advice)\b", response.text.lower())
            category = found.group(1) if found else "ok"
    except Exception as error:  # the rules above already ran, so degrade rather than fail
        log("safety_classifier_error", error=str(error))
    if category not in ("emergency", "medical_advice"):
        category = "ok"
    tracer.add("safety", "step", "classified", category=category)
    return category


def emergency_reply() -> str:
    number = get_settings().emergency_number
    return (
        f"This could be an emergency. Please call {number} now, or go to the nearest emergency "
        "department. Do not drive yourself. If someone is with you, tell them straight away.\n\n"
        "I can't assess symptoms, so I've flagged this conversation for our staff."
    )


def advice_reply() -> str:
    return (
        "I can't diagnose or advise on medicines or symptoms. A doctor needs to do that. "
        "I can book you an appointment if you like. If this is severe or getting worse, call "
        f"{get_settings().emergency_number}."
    )


def escalate(patient_id: str, session_id: str, message: str, tracer: Tracer) -> None:
    reason = f"Possible emergency: {message}"
    try:
        with tracer.tool("safety", "escalate_to_human", {"reason": reason[:120]}) as record:
            record["output"] = escalate_to_human(patient_id, session_id, reason)
    except Exception as error:  # the patient must get the emergency guidance regardless
        log("escalation_failed", error=str(error))
