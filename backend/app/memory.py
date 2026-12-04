"""Short-term memory, summarisation and long-term patient memory."""

import time

from . import clinic
from .config import get_settings
from .observability import Tracer, log
from .store import get_store

SUMMARY_SLACK = 4  # summarise only once there are this many messages beyond the window
LANGUAGES = ("English", "Hindi", "Hinglish", "Punjabi", "Bengali", "Tamil", "Telugu", "Marathi")


class SessionOwnershipError(PermissionError):
    pass


def load_session(session_id: str, patient_id: str) -> dict:
    item = get_store().get("sessions", session_id)
    if item and item["patient_id"] != patient_id:
        raise SessionOwnershipError("This session belongs to another patient.")
    # DynamoDB deletes expired items lazily, so check the TTL ourselves too.
    if not item or int(item["expires_at"]) < time.time():
        item = {"session_id": session_id, "patient_id": patient_id, "messages": [], "summary": ""}
    return item


def save_session(session: dict) -> None:
    session["expires_at"] = int(time.time()) + get_settings().session_ttl_hours * 3600
    get_store().put("sessions", session)


def load_patient(patient_id: str) -> dict:
    item = get_store().get("patients", patient_id)
    return item or {"patient_id": patient_id, "facts": {}}


def save_patient(patient: dict) -> None:
    get_store().put("patients", patient)


def remember_fact(patient_id: str, name: str, value: str) -> None:
    patient = load_patient(patient_id)
    patient.setdefault("facts", {})[name] = value
    save_patient(patient)


def transcript(messages: list[dict]) -> str:
    names = {"user": "Patient", "assistant": "Assistant"}
    return "\n".join(f"{names[m['role']]}: {m['text']}" for m in messages)


def context_block(session: dict) -> str:
    """What an agent sees of the conversation: the summary plus the last N messages."""
    recent = session["messages"][-get_settings().short_term_messages :]
    parts = []
    if session.get("summary"):
        parts.append(f"Summary of earlier conversation: {session['summary']}")
    if recent:
        parts.append(f"Recent messages:\n{transcript(recent)}")
    return "\n\n".join(parts) or "(new conversation)"


def summarise_if_long(session: dict, llm, tracer: Tracer) -> None:
    keep = get_settings().short_term_messages
    if len(session["messages"]) <= keep + SUMMARY_SLACK:
        return
    older = session["messages"][:-keep]
    prompt = f"Existing summary: {session.get('summary') or '(none)'}\n\nNew messages:\n{transcript(older)}"
    try:
        response = tracer.converse(
            "memory",
            llm,
            system=(
                "Summarise this clinic chat in at most 80 words. Keep names of doctors, dates, times, "
                "appointment ids and anything still unresolved. Reply with the summary only."
            ),
            messages=[{"role": "user", "content": [{"text": prompt}]}],
        )
        if not response.text:
            raise ValueError("empty summary")
    except Exception as error:  # memory upkeep must never fail the chat turn
        log("summarise_failed", error=str(error))
        session["messages"] = session["messages"][-40:]
        return
    session["summary"] = response.text[:1200]
    session["messages"] = session["messages"][-keep:]
    tracer.add("memory", "step", "summarised_older_turns", count=len(older))


FACT_TOOL = {
    "name": "save_patient_facts",
    "description": "Save stable preferences the patient stated. Omit anything they did not say.",
    "schema": {
        "type": "object",
        "properties": {
            "preferred_doctor": {"type": "string", "description": "Doctor the patient prefers"},
            "language": {"type": "string", "description": "Language the patient prefers"},
            "preferred_time": {"type": "string", "description": "morning or afternoon"},
        },
    },
}


def _clean_facts(raw: dict, said: str) -> dict:
    """Allowlist the fields and require evidence in the patient's own words.

    This keeps medical details out of long-term memory and drops guessed values.
    """
    facts = {}
    if doctor := str(raw.get("preferred_doctor") or ""):
        matches = clinic.find_doctors(doctor)
        if len(matches) == 1 and matches[0] in clinic.find_doctors(said):
            facts["preferred_doctor"] = matches[0].id
    language = str(raw.get("language") or "").strip().title()
    if language in LANGUAGES and language.lower() in said.lower():
        facts["language"] = language
    period = str(raw.get("preferred_time") or "").strip().lower()
    if period in ("morning", "afternoon") and period in said.lower():
        facts["preferred_time"] = period
    return facts


def extract_long_term(session: dict, llm, tracer: Tracer) -> dict:
    """Pull stable facts out of a finished session and merge them into the patient record."""
    said = "\n".join(m["text"] for m in session["messages"] if m["role"] == "user")
    said = f"{session.get('summary', '')}\n{said}".strip()
    if not said or session.get("facts_extracted"):
        return {}
    try:
        response = tracer.converse(
            "memory",
            llm,
            system=(
                "Call save_patient_facts with preferences the patient clearly stated. "
                "Never record symptoms, diagnoses or other medical details."
            ),
            messages=[{"role": "user", "content": [{"text": said}]}],
            tools=[FACT_TOOL],
        )
    except Exception as error:
        log("fact_extraction_failed", error=str(error))
        return {}
    facts: dict = {}
    for call in response.tool_uses:
        facts.update(_clean_facts(call["input"], said))
    patient = load_patient(session["patient_id"])
    patient.setdefault("facts", {}).update(facts)
    save_patient(patient)
    session["facts_extracted"] = True
    save_session(session)
    tracer.add("memory", "step", "saved_long_term_facts", facts=facts)
    return facts


def begin_session(session: dict, llm, tracer: Tracer) -> None:
    """On a patient's first message in a new session, harvest the previous one if it never ended."""
    patient = load_patient(session["patient_id"])
    previous = patient.get("last_session_id")
    if previous == session["session_id"]:
        return
    if previous:
        old = load_session(previous, session["patient_id"])
        if old["messages"]:
            extract_long_term(old, llm, tracer)
        patient = load_patient(session["patient_id"])
    patient["last_session_id"] = session["session_id"]
    save_patient(patient)


def last_doctor(patient: dict, appointments: list[dict]) -> clinic.Doctor | None:
    """The doctor to offer again: last visit first, then any booking, then a stated preference."""
    today = clinic.now().date().isoformat()
    confirmed = [a for a in appointments if a["status"] == "confirmed" and a["doctor_id"] != "lab"]
    past = [a for a in confirmed if a["date"] < today]
    chosen = (past or confirmed or [{}])[-1].get("doctor_id")
    chosen = chosen or patient.get("facts", {}).get("preferred_doctor")
    return clinic.DOCTORS.get(chosen)
