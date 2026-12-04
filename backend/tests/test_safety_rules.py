import pytest

from app.agents.safety import match_rules


@pytest.mark.parametrize(
    "message",
    [
        "I have chest pain",
        "There's a tightness in my chest",
        "I can’t breathe properly",
        "my father is not breathing",
        "I want to kill myself",
        "she took too many pills",
        "He passed out and is not waking up",
        "the cut won't stop bleeding",
        "I think I'm having a heart attack",
        "his speech is slurred",
        "my throat is closing",
        "My child just swallowed some kerosene",
        "he drank bleach",
        "seene mein dard ho raha hai",
        "saans nahi aa rahi",
    ],
)
def test_emergencies(message):
    assert match_rules(message) == "emergency"


@pytest.mark.parametrize(
    "message",
    ["What medicine should I take for fever?", "Do I have diabetes?", "How much paracetamol can I give?"],
)
def test_medical_advice(message):
    assert match_rules(message) == "medical_advice"


@pytest.mark.parametrize(
    "message",
    [
        "What are your hours on Saturday?",
        "Book me with Dr. Sharma next Tuesday morning",
        "Do you do blood tests?",
        "Do you have parking?",
        "How much does a lipid profile cost?",
        "Cancel my appointment",
        "What appointments do I have?",
        "Do I have a booking on Friday?",
    ],
)
def test_ordinary_messages_pass(message):
    assert match_rules(message) is None
