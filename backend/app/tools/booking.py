"""Booking tools.

Two rules are enforced here in code, not in a prompt:
1. The patient id comes from the authenticated request. The model can never supply it.
2. The model cannot write. book/cancel only return a *pending action*; `execute` runs it
   after the patient says yes.
"""

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import clinic
from ..store import Conflict, get_store


class ToolError(ValueError):
    """An error the model can read and correct."""


class _Input(BaseModel):
    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True)


class AvailabilityInput(_Input):
    doctor: str = Field(description="Doctor id, name or specialty, e.g. dr-sharma or lab")
    date: str = Field(description="YYYY-MM-DD")
    period: str | None = Field(default=None, description="Optional: morning or afternoon")


class BookInput(_Input):
    doctor: str = Field(description="Doctor id, name or specialty")
    date: str = Field(description="YYYY-MM-DD")
    time: str = Field(description="Slot start time, HH:MM 24-hour")


class CancelInput(_Input):
    appointment_id: str = Field(description="Id returned by get_my_appointments, like apt_1a2b3c4d")


class NoInput(_Input):
    pass


def _slot_key(doctor_id: str, day: str, slot: str) -> str:
    return f"SLOT#{doctor_id}#{day}#{slot}"


def _patient_key(patient_id: str, day: str, slot: str) -> str:
    return f"PATIENT#{patient_id}#{day}#{slot}"


def _exists(key: str) -> bool:
    return get_store().get("appointments", key) is not None


def free_slots(doctor: clinic.Doctor, day) -> list[str]:
    return [s for s in clinic.slots_for(doctor, day) if not _exists(_slot_key(doctor.id, day.isoformat(), s))]


def check_availability(patient_id: str, args: AvailabilityInput) -> dict:
    doctor = clinic.resolve_doctor(args.doctor)
    day = clinic.resolve_date(args.date)
    slots = free_slots(doctor, day)
    if (args.period or "").lower() == "morning":
        slots = [s for s in slots if s < "12:00"]
    elif (args.period or "").lower() == "afternoon":
        slots = [s for s in slots if s >= "12:00"]
    result = {
        "doctor_id": doctor.id,
        "doctor": doctor.name,
        "date": day.isoformat(),
        "day": clinic.pretty_date(day.isoformat()),
        "free_slots": slots,
    }
    if not slots:
        result["note"] = f"No free slots. {doctor.name} works {doctor.hours()}."
    return result


def book_appointment(patient_id: str, args: BookInput) -> dict:
    """Validate and propose. Nothing is written until `execute`."""
    doctor = clinic.resolve_doctor(args.doctor)
    day = clinic.resolve_date(args.date)
    slot = clinic.parse_time(args.time)
    free = free_slots(doctor, day)
    if slot not in free:
        listed = ", ".join(free) or "none that day"
        raise ToolError(f"{slot} is not available with {doctor.name} on {day}. Free slots: {listed}")
    if _exists(_patient_key(patient_id, day.isoformat(), slot)):
        raise ToolError(f"You already have another appointment on {day} at {slot}.")
    return {
        "status": "awaiting_confirmation",
        "pending_action": {
            "type": "book",
            "doctor_id": doctor.id,
            "date": day.isoformat(),
            "time": slot,
            "summary": f"{doctor.name} on {clinic.pretty_date(day.isoformat())} at {slot}",
        },
    }


def my_appointments(patient_id: str) -> list[dict]:
    """All of this patient's appointments, oldest first (including cancelled ones)."""
    return sorted(get_store().appointments_for(patient_id), key=lambda a: (a["date"], a["time"]))


def upcoming(patient_id: str) -> list[dict]:
    moment = clinic.now().strftime("%Y-%m-%d %H:%M")
    return [
        {
            "appointment_id": a["appointment_id"],
            "doctor": clinic.DOCTORS[a["doctor_id"]].name,
            "date": a["date"],
            "day": clinic.pretty_date(a["date"]),
            "time": a["time"],
        }
        for a in my_appointments(patient_id)
        if a["status"] == "confirmed" and f"{a['date']} {a['time']}" >= moment
    ]


def get_my_appointments(patient_id: str, args: NoInput) -> dict:
    return {"appointments": upcoming(patient_id)}


def _owned(patient_id: str, appointment_id: str) -> dict:
    item = get_store().get("appointments", appointment_id)
    # Same message for "missing" and "someone else's", so ids cannot be probed.
    if not item or item.get("patient_id") != patient_id or "doctor_id" not in item:
        # Tell the model what to use instead, or it concludes the patient has no appointments.
        own = "; ".join(
            f"{a['appointment_id']} = {a['doctor']}, {a['date']} {a['time']}" for a in upcoming(patient_id)
        )
        raise ToolError(
            f"No appointment {appointment_id} found for you. "
            + (f"Use one of these ids: {own}" if own else "You have no upcoming appointments.")
        )
    if item["status"] != "confirmed":
        raise ToolError(f"Appointment {appointment_id} is already cancelled.")
    return item


def cancel_appointment(patient_id: str, args: CancelInput) -> dict:
    item = _owned(patient_id, args.appointment_id.strip())
    doctor = clinic.DOCTORS[item["doctor_id"]]
    return {
        "status": "awaiting_confirmation",
        "pending_action": {
            "type": "cancel",
            "appointment_id": item["appointment_id"],
            "summary": f"{doctor.name} on {clinic.pretty_date(item['date'])} at {item['time']}",
        },
    }


def execute(patient_id: str, action: dict) -> dict:
    """Perform a confirmed action atomically."""
    if action["type"] == "book":
        doctor = clinic.DOCTORS[action["doctor_id"]]
        day, slot = action["date"], action["time"]
        if slot not in clinic.slots_for(doctor, clinic.resolve_date(day)):
            raise ToolError("That slot is no longer available.")
        appointment_id = f"apt_{uuid.uuid4().hex[:8]}"
        record = {
            "appointment_id": appointment_id,
            "patient_id": patient_id,
            "doctor_id": doctor.id,
            "date": day,
            "time": slot,
            "status": "confirmed",
            "created_at": datetime.now(UTC).isoformat(),
        }
        # The two lock keys make double booking impossible, even with concurrent requests.
        locks = [_slot_key(doctor.id, day, slot), _patient_key(patient_id, day, slot)]
        try:
            get_store().book(record, locks)
        except Conflict as error:
            raise ToolError("Sorry, that slot was just taken. Please pick another time.") from error
        return record
    if action["type"] == "cancel":
        item = _owned(patient_id, action["appointment_id"])
        locks = [
            _slot_key(item["doctor_id"], item["date"], item["time"]),
            _patient_key(patient_id, item["date"], item["time"]),
        ]
        try:
            get_store().cancel(item["appointment_id"], locks)
        except Conflict as error:
            raise ToolError("That appointment could not be cancelled. Please try again.") from error
        return {**item, "status": "cancelled"}
    raise ToolError(f"Unknown action {action['type']}")


TOOLS = {
    "check_availability": (check_availability, AvailabilityInput, "List free slots for a doctor on a date."),
    "book_appointment": (
        book_appointment,
        BookInput,
        "Propose a booking. The patient is then asked to confirm; nothing is booked before that.",
    ),
    "cancel_appointment": (
        cancel_appointment,
        CancelInput,
        "Propose cancelling an appointment. The patient is then asked to confirm.",
    ),
    "get_my_appointments": (get_my_appointments, NoInput, "List this patient's upcoming appointments."),
}


def _schema(model: type[BaseModel]) -> dict:
    """A compact JSON schema: small models do better without pydantic's anyOf/title noise."""
    properties = {
        name: {"type": "string", "description": info.description or name}
        for name, info in model.model_fields.items()
    }
    required = [name for name, info in model.model_fields.items() if info.is_required()]
    return {"type": "object", "properties": properties, "required": required}


def tool_specs() -> list[dict]:
    return [
        {"name": name, "description": description, "schema": _schema(model)}
        for name, (_, model, description) in TOOLS.items()
    ]


def run_tool(name: str, patient_id: str, raw: dict) -> dict:
    """Validate, then run. Every failure becomes a ToolError the model can act on."""
    if name not in TOOLS:
        raise ToolError(f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}")
    function, model, _ = TOOLS[name]
    try:
        args = model.model_validate(raw or {})
    except ValidationError as error:
        problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors())
        raise ToolError(f"Invalid input for {name}: {problems}") from error
    try:
        return function(patient_id, args)
    except ToolError:
        raise
    except ValueError as error:
        raise ToolError(str(error)) from error
