from datetime import date, timedelta

import pytest

from app import clinic
from app.tools import booking
from app.tools.booking import ToolError


def next_day(weekday: int) -> str:
    today = clinic.now().date()
    return (today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1)).isoformat()


TUESDAY = date(2026, 12, 1)


@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("today", date(2026, 12, 1)),
        ("tomorrow", date(2026, 12, 2)),
        ("next Tuesday", date(2026, 12, 8)),
        ("friday", date(2026, 12, 4)),
        ("2026-12-24", date(2026, 12, 24)),
    ],
)
def test_resolve_date(phrase, expected):
    assert clinic.resolve_date(phrase, TUESDAY) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("9:30", "09:30"), ("9.30 am", "09:30"), ("2pm", "14:00"), ("12 am", "00:00"), ("14:00", "14:00")],
)
def test_parse_time(raw, expected):
    assert clinic.parse_time(raw) == expected


@pytest.mark.parametrize("raw", ["9", "25:00", "13pm", "soon"])
def test_parse_time_rejects(raw):
    with pytest.raises(ValueError):
        clinic.parse_time(raw)


def test_doctor_lookup():
    assert clinic.resolve_doctor("Dr. Sharma").id == "dr-sharma"
    assert clinic.resolve_doctor("blood test").id == "lab"
    with pytest.raises(ValueError):
        clinic.resolve_doctor("Dr. Strange")


def book(patient, doctor="dr-sharma", day=None, slot="09:30"):
    proposal = booking.run_tool(
        "book_appointment", patient, {"doctor": doctor, "date": day or next_day(1), "time": slot}
    )
    return booking.execute(patient, proposal["pending_action"])


def test_proposal_writes_nothing():
    booking.run_tool("book_appointment", "p1", {"doctor": "sharma", "date": next_day(1), "time": "09:30"})
    assert booking.my_appointments("p1") == []


def test_book_then_slot_disappears():
    day = next_day(1)
    book("p1", day=day)
    free = booking.run_tool("check_availability", "p2", {"doctor": "sharma", "date": day})["free_slots"]
    assert "09:30" not in free and "10:00" in free
    assert [a["time"] for a in booking.upcoming("p1")] == ["09:30"]


def test_double_booking_blocked_even_after_both_proposals():
    args = {"doctor": "sharma", "date": next_day(1), "time": "09:30"}
    first = booking.run_tool("book_appointment", "p1", args)["pending_action"]
    second = booking.run_tool("book_appointment", "p2", args)["pending_action"]
    booking.execute("p1", first)
    with pytest.raises(ToolError, match="just taken"):
        booking.execute("p2", second)
    assert booking.my_appointments("p2") == []


def test_patient_cannot_be_in_two_places():
    day = next_day(1)
    book("p1", "sharma", day, "10:00")
    with pytest.raises(ToolError, match="already have"):
        booking.run_tool("book_appointment", "p1", {"doctor": "nair", "date": day, "time": "10:00"})


def test_cancel_frees_the_slot():
    day = next_day(1)
    record = book("p1", day=day)
    proposal = booking.run_tool("cancel_appointment", "p1", {"appointment_id": record["appointment_id"]})
    assert booking.upcoming("p1"), "nothing changes before confirmation"
    booking.execute("p1", proposal["pending_action"])
    assert booking.upcoming("p1") == []
    assert book("p2", day=day)["status"] == "confirmed"


def test_wrong_id_error_lists_only_your_own_ids():
    mine, theirs = book("p1", slot="09:00"), book("p2", slot="09:30")
    with pytest.raises(ToolError) as error:
        booking.run_tool("cancel_appointment", "p1", {"appointment_id": "get_my_appointments"})
    assert mine["appointment_id"] in str(error.value)
    assert theirs["appointment_id"] not in str(error.value)


def test_other_patients_appointments_are_invisible():
    record = book("p1")
    assert booking.run_tool("get_my_appointments", "p2", {"patient_id": "p1"}) == {"appointments": []}
    with pytest.raises(ToolError, match="No appointment"):
        booking.run_tool("cancel_appointment", "p2", {"appointment_id": record["appointment_id"]})
    with pytest.raises(ToolError, match="No appointment"):
        booking.execute("p2", {"type": "cancel", "appointment_id": record["appointment_id"]})


@pytest.mark.parametrize(
    "tool, args, message",
    [
        ("check_availability", {"doctor": "sharma"}, "date"),
        ("check_availability", {"doctor": "nobody", "date": "tomorrow"}, "Valid options"),
        ("check_availability", {"doctor": "sharma", "date": "2020-01-01"}, "past"),
        ("book_appointment", {"doctor": "sharma", "date": "soonish", "time": "9:00"}, "YYYY-MM-DD"),
        ("drop_tables", {}, "Unknown tool"),
    ],
)
def test_bad_tool_calls_return_readable_errors(tool, args, message):
    with pytest.raises(ToolError, match=message):
        booking.run_tool(tool, "p1", args)


@pytest.mark.parametrize(
    "message, expected",
    [
        ("next Tuesday morning please", "tuesday"),
        ("can I come tomorrow?", "tomorrow"),
        ("Friday or Saturday", None),
        ("not Friday", None),
        ("the day after tomorrow", None),
        ("Tuesday 15 December", None),
        ("Dec 15", None),
        ("book a slot", None),
    ],
)
def test_mentioned_day(message, expected):
    assert clinic.mentioned_day(message) == expected


def test_made_up_cancel_id_is_matched_only_when_unambiguous():
    from app.agents.booking import match_appointment

    appointments = [
        {"appointment_id": "apt_1", "doctor": "Dr. Ananya Sharma", "date": next_day(4)},
        {"appointment_id": "apt_2", "doctor": "Pathology Lab", "date": next_day(3)},
    ]
    assert match_appointment("nonsense", "cancel my blood test", appointments) == "apt_2"
    assert match_appointment("nonsense", "cancel Friday's visit", appointments) == "apt_1"
    assert match_appointment("nonsense", "cancel my appointment", appointments) == "nonsense"
    assert match_appointment("nonsense", "cancel Dr. Nair", appointments) == "nonsense"
    assert match_appointment("apt_1", "cancel my blood test", appointments) == "apt_1"
