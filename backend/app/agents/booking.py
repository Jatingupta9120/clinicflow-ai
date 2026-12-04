"""Finds slots, proposes bookings and cancellations. It can never write (see tools/booking.py)."""

import re
from datetime import timedelta

from .. import clinic
from ..observability import Tracer
from ..tools import booking as tools
from .base import tool_loop, user_message

SYSTEM = """You book appointments at {clinic}.
Today is {today}. Upcoming dates: {calendar}.
Doctors:
{doctors}

Rules:
- Use the tools for anything about slots or appointments. Never invent slots, ids or bookings.
- Convert days like "next Tuesday" to YYYY-MM-DD using the dates above.
- A weekday name always means the first one in the upcoming dates, even if today is that weekday.
  Never ask which week; check availability for that date. Use today only if the patient says today.
- If the doctor or day is missing, ask one short question.
- If the patient gave no exact time, call check_availability and offer up to four free slots.
- When the patient has chosen doctor, date and time, call book_appointment. The system then asks
  them to confirm, so do not ask for confirmation yourself.
- To cancel, call get_my_appointments to find the id, then cancel_appointment.
- Never say something is booked or cancelled. Reply in at most three short sentences.
{memory}"""

CLAIMS = re.compile(
    r"\b(i(?:'ve| have)(?: now| successfully)? (?:booked|cancell?ed|scheduled|confirmed)"
    r"|(?:has|have) been (?:booked|cancell?ed|scheduled|confirmed)"
    r"|(?:is|are) (?:now )?(?:booked|confirmed|cancell?ed|scheduled)"
    r"|successfully (?:booked|cancell?ed|scheduled))",
    re.IGNORECASE,
)
CANCEL_INTENT = re.compile(
    r"cancel|resched|delete|remove|can'?t make|cannot make|won'?t make|move my|change my|radd", re.IGNORECASE
)
NOT_CHANGED = (
    "I haven't changed anything yet. Tell me the doctor, day and time, "
    "and I'll ask you to confirm before booking."
)


def system_prompt(clinic_name: str, memory: str) -> str:
    today = clinic.now().date()
    calendar = ", ".join(
        f"{(today + timedelta(days=i)):%a} {(today + timedelta(days=i)).isoformat()}" for i in range(1, 15)
    )
    doctors = "\n".join(f"- {d.id}: {d.name}, {d.specialty}, {d.hours()}" for d in clinic.DOCTORS.values())
    return SYSTEM.format(
        clinic=clinic_name,
        today=f"{today:%A} {today.isoformat()}",
        calendar=calendar,
        doctors=doctors,
        memory=f"What we remember about this patient: {memory}" if memory else "",
    )


PICK = re.compile(
    r"\W*(?:(?:ok(?:ay)?|yes|book|take|i'?ll take|the|at)[\s,]+)*"
    r"(\d{1,2}(?:[:.]\d{2})?\s*(?:[ap]\.?m\.?)?)"
    r"(?:\s+(?:one|slot|works|is fine|please))*\W*",
    re.IGNORECASE,
)


def confirm_question(action: dict) -> str:
    verb = "book" if action["type"] == "book" else "cancel"
    return f"Please confirm: shall I {verb} {action['summary']}? Reply yes or no."


def pick_offered_slot(message: str, offer: dict | None, patient_id: str, tracer: Tracer):
    """ "9:30 please" right after we listed slots needs no model. Returns (reply, pending) or None."""
    match = PICK.fullmatch(message)
    if not offer or not match:
        return None
    try:
        slot = clinic.parse_time(match.group(1))
    except ValueError:
        return None
    if slot not in offer["slots"]:
        return None
    args = {"doctor": offer["doctor_id"], "date": offer["date"], "time": slot}
    try:
        with tracer.tool("booking", "book_appointment", args) as record:
            record["output"] = body = tools.run_tool("book_appointment", patient_id, args)
    except ValueError as error:
        return str(error), None
    return confirm_question(body["pending_action"]), body["pending_action"]


def match_appointment(given: str, message: str, appointments: list[dict]) -> str:
    """Replace an id the model made up, but only if the patient's words leave exactly one candidate."""
    if any(a["appointment_id"] == given for a in appointments):
        return given
    named = {d.name for d in clinic.find_doctors(message)}
    day = clinic.mentioned_day(message)
    wanted = clinic.resolve_date(day).isoformat() if day else None
    matches = [
        a for a in appointments if (not named or a["doctor"] in named) and (not wanted or a["date"] == wanted)
    ]
    return matches[0]["appointment_id"] if len(matches) == 1 else given


def ground_arguments(name: str, raw: dict, message: str, patient_id: str = "") -> dict:
    """The patient's own words beat the model's guess for doctors, relative days and appointment ids."""
    if name == "cancel_appointment":
        given = str(raw.get("appointment_id", ""))
        return {**raw, "appointment_id": match_appointment(given, message, tools.upcoming(patient_id))}
    if name not in ("check_availability", "book_appointment"):
        return raw
    grounded = dict(raw)
    named = clinic.find_doctors(message)
    if len(named) == 1:
        grounded["doctor"] = named[0].id
    if day := clinic.mentioned_day(message):
        grounded["date"] = clinic.resolve_date(day).isoformat()
    return grounded


def run(
    task: str,
    context: str,
    patient_id: str,
    llm,
    tracer: Tracer,
    clinic_name: str,
    memory: str = "",
    message: str = "",
    earlier: tuple[str, ...] = (),
):
    """Returns (reply, pending_action or None, offered slots or None).

    `message` is the patient's current text and `earlier` their recent ones.
    """
    message = message or task
    used: list[tuple[str, dict]] = []

    def run_tool(name: str, raw: dict):
        if name == "cancel_appointment" and not any(CANCEL_INTENT.search(t) for t in (message, *earlier)):
            raise ValueError("The patient has not asked to cancel anything. Answer their actual request.")
        body = tools.run_tool(name, patient_id, ground_arguments(name, raw, message, patient_id))
        used.append((name, body))
        return body, "pending_action" in body

    text, _, stopped = tool_loop(
        "booking",
        llm,
        tracer,
        system_prompt(clinic_name, memory),
        [user_message(f"{context}\n\nPatient's message: {message}\nYour part: {task}")],
        tools.tool_specs(),
        run_tool,
    )
    if stopped:
        action = stopped["pending_action"]
        return confirm_question(action), action, None
    if text.lstrip().startswith(("{", "[{", "<tool")):  # a tool call written out as text
        text = ""
    if CLAIMS.search(text):
        tracer.add("booking", "step", "blocked_unverified_claim")
        text = NOT_CHANGED
    if not text:
        text = _fallback(used)
    return text, None, _offer(used)


def _offer(used: list[tuple[str, dict]]) -> dict | None:
    for name, body in reversed(used):
        if name == "check_availability" and body["free_slots"]:
            return {"doctor_id": body["doctor_id"], "date": body["date"], "slots": body["free_slots"]}
    return None


def _fallback(used: list[tuple[str, dict]]) -> str:
    """If the model produced no text, describe the last tool result ourselves."""
    for name, body in reversed(used):
        if name == "check_availability":
            if body["free_slots"]:
                return (
                    f"{body['doctor']} has these free slots on {body['day']}: "
                    f"{', '.join(body['free_slots'][:4])}. Which one would you like?"
                )
            return body["note"]
        if name == "get_my_appointments":
            if not body["appointments"]:
                return "You have no upcoming appointments."
            listed = "; ".join(
                f"{a['doctor']} on {a['day']} at {a['time']} ({a['appointment_id']})"
                for a in body["appointments"]
            )
            return f"Your upcoming appointments: {listed}."
    return "Sorry, I couldn't complete that. Please tell me the doctor and the day you want."
