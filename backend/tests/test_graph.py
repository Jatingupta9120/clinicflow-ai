"""End-to-end turns through the real graph, with a scripted model."""

import pytest
from conftest import ScriptedLLM, call, text
from test_clinic_and_booking import next_day

from app import memory
from app.embeddings import HashEmbedder
from app.graph import confirmation
from app.llm import LLMError
from app.service import chat
from app.tools import booking

SAFE = call("report_assessment", category="ok")


def route(*agents):
    return call("route", steps=[{"agent": a, "task": f"{a} part"} for a in agents])


def turn(llm, message, session="session-1", patient="p1", embedder=None):
    return chat(patient, session, message, llm=llm, embedder=embedder or HashEmbedder())


def test_emergency_stops_everything_even_without_a_model():
    llm = ScriptedLLM()  # any model call would fail the test
    result = turn(llm, "I have chest pain and want to book an appointment")
    assert result.category == "emergency"
    assert result.agents == ["safety"]
    assert "112" in result.reply
    assert any(e["name"] == "escalate_to_human" and e["ok"] for e in result.trace)
    assert llm.requests == []


def test_medical_advice_is_refused():
    llm = ScriptedLLM(call("report_assessment", category="medical_advice"))
    result = turn(llm, "My rash looks odd, any thoughts on it?")
    assert result.agents == ["safety"] and "can't diagnose" in result.reply


def booking_proposal(day):
    return ScriptedLLM(
        SAFE, route("booking"), call("book_appointment", doctor="dr-sharma", date=day, time="09:30")
    )


def test_booking_needs_confirmation_then_writes():
    day = next_day(1)
    first = turn(booking_proposal(day), "Book Dr. Sharma on Tuesday at 9:30")
    assert first.pending_action["time"] == "09:30" and "Please confirm" in first.reply
    assert booking.my_appointments("p1") == []

    quiet = ScriptedLLM()  # confirming needs no model at all
    second = turn(quiet, "yes please")
    assert "You're booked" in second.reply and second.pending_action is None
    assert [a["status"] for a in booking.my_appointments("p1")] == ["confirmed"]
    assert memory.load_patient("p1")["facts"]["preferred_doctor"] == "dr-sharma"


def test_saying_no_changes_nothing():
    turn(booking_proposal(next_day(1)), "Book Dr. Sharma on Tuesday at 9:30")
    result = turn(ScriptedLLM(), "no thanks")
    assert "haven't changed anything" in result.reply
    assert booking.my_appointments("p1") == []


def test_unrelated_message_drops_the_pending_action():
    turn(booking_proposal(next_day(1)), "Book Dr. Sharma on Tuesday at 9:30")
    turn(ScriptedLLM(SAFE, route()), "hello")
    turn(ScriptedLLM(SAFE, route("booking"), text("Which day would you like?")), "yes")
    assert booking.my_appointments("p1") == []


@pytest.mark.parametrize(
    "message, action, expected",
    [
        ("yes", "book", True),
        ("Yes, book it.", "book", True),
        ("haan ji", "book", True),
        ("cancel it", "cancel", True),
        ("cancel it", "book", False),
        ("book it", "cancel", False),
        ("don't", "book", False),
        ("yes but make it 11:00", "book", None),
        ("no, book 10:00 instead", "book", None),
    ],
)
def test_confirmation_parsing(message, action, expected):
    assert confirmation(message, action) is expected


def test_model_cannot_claim_a_booking_it_never_made():
    llm = ScriptedLLM(SAFE, route("booking"), text("Your appointment has been booked!"))
    result = turn(llm, "book something")
    assert "haven't changed anything" in result.reply


def test_tool_error_goes_back_to_the_model_which_retries():
    day = next_day(1)
    llm = ScriptedLLM(
        SAFE,
        route("booking"),
        call("check_availability", doctor="dr-nobody", date=day),
        call("check_availability", doctor="dr-sharma", date=day),
        text("Dr. Sharma is free at 09:00."),
    )
    result = turn(llm, "any slots on Tuesday?")
    assert result.reply == "Dr. Sharma is free at 09:00."
    assert result.usage["llm_calls"] == 5
    sent_back = llm.requests[3]["messages"][-1]["content"][0]["toolResult"]
    assert sent_back["status"] == "error"


def test_returning_patient_is_offered_the_same_doctor():
    memory.remember_fact("p1", "preferred_doctor", "dr-sharma")
    result = turn(ScriptedLLM(SAFE, route("booking")), "I want to book an appointment", "session-2")
    assert result.reply == "You usually prefer Dr. Ananya Sharma. Same doctor?"


def test_mixed_request_runs_faq_then_booking(corpus):
    llm = ScriptedLLM(
        SAFE,
        route("booking", "faq"),  # wrong order on purpose: the supervisor code fixes it
        call("search_clinic_docs", query="blood tests"),
        text("Yes, we do blood tests at our in-house lab [1]."),
        text("The lab has slots on Friday morning. Which time suits you?"),
    )
    result = turn(llm, "Do you do blood tests, and can I book one Friday?", embedder=corpus)
    assert result.agents == ["faq", "booking"]
    assert result.reply.index("blood tests") < result.reply.index("Which time")
    assert result.citations[0]["source"] == "lab-services.md"


def test_answer_without_citation_is_retried_then_refused(corpus):
    llm = ScriptedLLM(
        SAFE,
        route("faq"),
        call("search_clinic_docs", query="MRI scan"),
        text("Yes, MRI scans cost Rs 5000."),
        text("It really is Rs 5000, trust me [99]."),
    )
    result = turn(llm, "How much is an MRI scan?", embedder=corpus)
    assert result.reply.startswith("I don't know")
    assert result.citations == []


def test_faq_searches_even_if_the_model_skips_the_tool(corpus):
    llm = ScriptedLLM(
        SAFE, route("faq"), text("We open at 8."), text("The clinic opens at 8:00 AM on weekdays [1].")
    )
    result = turn(llm, "What are your opening hours?", embedder=corpus)
    assert result.citations and "[1]" in result.reply


def test_long_sessions_are_summarised():
    responses = []
    for _ in range(6):
        responses += [SAFE, route()]
    responses += [SAFE, route(), text("Patient asked greetings repeatedly.")]
    llm = ScriptedLLM(*responses)
    for _ in range(7):
        turn(llm, "hello")
    session = memory.load_session("session-1", "p1")
    assert session["summary"] == "Patient asked greetings repeatedly."
    assert len(session["messages"]) == 8


def test_ended_session_is_turned_into_long_term_memory():
    turn(ScriptedLLM(SAFE, route()), "hello, I prefer Hindi and Dr. Nair", "session-a")
    llm = ScriptedLLM(
        call("save_patient_facts", preferred_doctor="Dr. Nair", language="Hindi", preferred_time="morning"),
        SAFE,
        route(),
    )
    turn(llm, "hello", "session-b")
    # "morning" was never said, so it is not stored.
    assert memory.load_patient("p1")["facts"] == {"preferred_doctor": "dr-nair", "language": "Hindi"}


def test_sessions_cannot_be_shared_between_patients():
    turn(ScriptedLLM(SAFE, route()), "hello")
    with pytest.raises(memory.SessionOwnershipError):
        turn(ScriptedLLM(), "hello", patient="intruder")


def test_degrades_when_the_model_is_down(corpus):
    llm = ScriptedLLM(LLMError("down"), LLMError("down"), LLMError("down"))
    with pytest.raises(LLMError):
        turn(llm, "What are your hours?", embedder=corpus)
    emergency = turn(ScriptedLLM(), "I can't breathe", session="session-9")
    assert emergency.category == "emergency"


def test_bare_time_after_a_slot_list_proposes_that_slot():
    day = next_day(1)
    llm = ScriptedLLM(
        SAFE, route("booking"), call("check_availability", doctor="dr-sharma", date=day), text("Pick one.")
    )
    turn(llm, "Any slots with Dr. Sharma on Tuesday?")
    picked = turn(ScriptedLLM(SAFE, route("booking")), "9:30 please")
    assert picked.pending_action == {**picked.pending_action, "doctor_id": "dr-sharma", "time": "09:30"}
    assert booking.my_appointments("p1") == []
    assert "You're booked" in turn(ScriptedLLM(), "yes").reply


def test_supervisor_adds_the_question_the_model_dropped(corpus):
    llm = ScriptedLLM(
        SAFE,
        route("booking"),
        call("search_clinic_docs", query="blood tests"),
        text("Yes [1]."),
        text("Which time on Friday?"),
    )
    result = turn(llm, "Do you do blood tests, and can I book one Friday?", embedder=corpus)
    assert result.agents == ["faq", "booking"]


@pytest.mark.parametrize("message", ["Do you have slots tomorrow?", "Book me with Dr. Sharma on Monday"])
def test_pure_booking_requests_are_not_sent_to_faq(message):
    result = turn(ScriptedLLM(SAFE, route("booking"), text("Which time?")), message)
    assert result.agents == ["booking"]


def test_model_date_and_doctor_are_corrected_from_the_patients_words():
    wrong = call("check_availability", doctor="dr-sharma", date="2000-01-01")
    result = turn(
        ScriptedLLM(SAFE, route("booking"), wrong, text("Here you go.")),
        "Any blood test slots next Tuesday?",
    )
    used = next(e for e in result.trace if e["name"] == "check_availability")["output"]
    assert (used["doctor_id"], used["date"]) == ("lab", next_day(1))


def test_cancel_is_refused_unless_the_patient_asked():
    turn(booking_proposal(next_day(1)), "Book Dr. Sharma on Tuesday at 9:30")
    turn(ScriptedLLM(), "yes")
    apt = booking.upcoming("p1")[0]["appointment_id"]
    harvest = call("save_patient_facts")  # a new session first harvests the previous one
    cancel = call("cancel_appointment", appointment_id=apt)

    llm = ScriptedLLM(harvest, SAFE, route("booking"), cancel, text("You have one booking."))
    result = turn(llm, "What are my appointments?", session="session-2")
    assert result.pending_action is None and result.reply == "You have one booking."

    llm = ScriptedLLM(harvest, SAFE, route("booking"), cancel)
    assert turn(llm, "cancel it please", session="session-3").pending_action["type"] == "cancel"


def test_tool_call_written_as_text_is_not_shown():
    llm = ScriptedLLM(SAFE, route("booking"), text('{"name": "get_doctor_info", "parameters": {}}'))
    assert turn(llm, "book something").reply.startswith("Sorry")


@pytest.mark.parametrize("reply", ["9:30", "yes"])
def test_follow_up_reaches_booking_even_if_the_model_routes_nowhere(reply):
    day = next_day(1)
    llm = ScriptedLLM(
        SAFE, route("booking"), call("check_availability", doctor="dr-sharma", date=day), text("Pick one.")
    )
    turn(llm, "Any slots with Dr. Sharma on Tuesday?")
    follow = [SAFE, route()] + ([text("Which time?")] if reply == "yes" else [])
    assert turn(ScriptedLLM(*follow), reply).agents == ["booking"]
