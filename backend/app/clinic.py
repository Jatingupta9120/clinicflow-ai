"""The demo clinic: who can be booked and when. Greenfield Family Clinic is fictional."""

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .config import get_settings

CLINIC_NAME = "Greenfield Family Clinic"
BOOKING_WINDOW_DAYS = 60
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass(frozen=True)
class Doctor:
    id: str
    name: str
    specialty: str
    days: tuple[int, ...]  # 0 = Monday
    start: time
    end: time
    aliases: tuple[str, ...]
    slot_minutes: int = 30

    def hours(self) -> str:
        days = ", ".join(WEEKDAYS[d][:3] for d in self.days)
        return f"{days} {self.start:%H:%M}-{self.end:%H:%M}"


DOCTORS = {
    d.id: d
    for d in [
        Doctor(
            "dr-sharma",
            "Dr. Ananya Sharma",
            "General Physician",
            (0, 1, 2, 3, 4, 5),
            time(9),
            time(13),
            ("sharma", "ananya", "general physician", "gp", "physician"),
        ),
        Doctor(
            "dr-mehta",
            "Dr. Rohan Mehta",
            "Paediatrician",
            (0, 2, 4),
            time(14),
            time(18),
            ("mehta", "rohan", "paediatrician", "pediatrician", "child"),
        ),
        Doctor(
            "dr-nair",
            "Dr. Priya Nair",
            "Dermatologist",
            (1, 3, 5),
            time(10),
            time(14),
            ("nair", "priya", "dermatologist", "skin"),
        ),
        Doctor(
            "lab",
            "Pathology Lab",
            "Blood tests",
            (0, 1, 2, 3, 4, 5),
            time(7, 30),
            time(11),
            ("lab", "pathology", "blood", "blood test", "blood tests"),
        ),
    ]
}


def now() -> datetime:
    return datetime.now(ZoneInfo(get_settings().timezone))


def find_doctors(text: str) -> list[Doctor]:
    """Every doctor mentioned in free text, by id, name, specialty or common alias."""
    lowered = text.lower()
    return [
        d
        for d in DOCTORS.values()
        if any(re.search(rf"\b{re.escape(a)}s?\b", lowered) for a in (d.id, d.name.lower(), *d.aliases))
    ]


def resolve_doctor(text: str) -> Doctor:
    matches = find_doctors(str(text))
    if len(matches) != 1:
        options = "; ".join(f"{d.id} = {d.name} ({d.specialty})" for d in DOCTORS.values())
        raise ValueError(f"Could not identify one doctor from '{text}'. Valid options: {options}")
    return matches[0]


def resolve_date(text: str, today: date | None = None) -> date:
    """Accept YYYY-MM-DD, 'today', 'tomorrow' or a weekday name (the next one after today)."""
    today = today or now().date()
    value = str(text).strip().lower()
    if value == "today":
        return today
    if value == "tomorrow":
        return today + timedelta(days=1)
    for index, name in enumerate(WEEKDAYS):
        if re.fullmatch(rf"(?:(?:next|this|coming|on) )?{name.lower()}", value):
            return today + timedelta(days=(index - today.weekday() - 1) % 7 + 1)
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"Unrecognised date '{text}'. Use YYYY-MM-DD.") from None


MONTHS = r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"


def mentioned_day(message: str) -> str | None:
    """The single relative day the patient typed ('next Tuesday', 'tomorrow'), if unambiguous.

    Returns None when there is also a calendar date, or more than one day, so we never guess.
    """
    text = message.lower()
    explicit = (
        rf"\d{{4}}-\d\d-\d\d|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})|\b(?:{MONTHS})[a-z]*\s+\d{{1,2}}\b"
    )
    if re.search(explicit, text) or re.search(r"day after|week after|\bnot\b|\d(?:st|nd|rd|th)\b", text):
        return None
    days = "|".join(name.lower() for name in WEEKDAYS)
    found = re.findall(rf"\b(today|tomorrow|{days})s?\b", text)
    return found[0] if len(set(found)) == 1 else None


def parse_time(text: str) -> str:
    """Normalise '9:30', '9.30 am', '2pm' or '14:00' to HH:MM."""
    match = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*([ap])?\.?(?:m\.?)?\s*", str(text).lower())
    if not match or (match.group(2) is None and match.group(3) is None):
        raise ValueError(f"Unrecognised time '{text}'. Use HH:MM in 24-hour format.")
    hour, minute, half = int(match.group(1)), int(match.group(2) or 0), match.group(3)
    if half:
        if not 1 <= hour <= 12:
            raise ValueError(f"Unrecognised time '{text}'.")
        hour = hour % 12 + (12 if half == "p" else 0)
    if hour > 23 or minute > 59:
        raise ValueError(f"Unrecognised time '{text}'.")
    return f"{hour:02d}:{minute:02d}"


def slots_for(doctor: Doctor, day: date) -> list[str]:
    """All future slot start times on that day, ignoring existing bookings."""
    current = now()
    if day < current.date():
        raise ValueError(f"{day.isoformat()} is in the past. Today is {current.date().isoformat()}.")
    if day > current.date() + timedelta(days=BOOKING_WINDOW_DAYS):
        raise ValueError(f"Bookings open only {BOOKING_WINDOW_DAYS} days ahead.")
    if day.weekday() not in doctor.days:
        return []
    slots = []
    cursor = datetime.combine(day, doctor.start)
    while cursor < datetime.combine(day, doctor.end):
        if day > current.date() or cursor.time() > current.time():
            slots.append(f"{cursor:%H:%M}")
        cursor += timedelta(minutes=doctor.slot_minutes)
    return slots


def pretty_date(day: str) -> str:
    parsed = date.fromisoformat(day)
    return f"{parsed:%A} {parsed.day} {parsed:%B}"
