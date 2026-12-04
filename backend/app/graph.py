"""The LangGraph workflow.

load -> safety -> (blocked) ---------------------------> remember -> END
              \\-> confirm  (yes/no to a pending action) -> remember
              \\-> supervisor -> faq -> booking ---------> remember
"""

import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import clinic, memory
from .agents import booking, faq, safety, supervisor
from .observability import Tracer
from .tools import booking as booking_tools

_AGREE = r"yes|yeah|yep|yup|confirm(?:ed)?|ok(?:ay)?|sure|go ahead|do it|haan(?: ji)?|ji haan"
_REFUSE = r"no|nope|don'?t|do not|stop|never ?mind|nahi"


def confirmation(message: str, action_type: str) -> bool | None:
    """True = yes, False = no, None = something else. Only whole-message answers count.

    "book it" agrees only to a booking and "cancel it" only to a cancellation, so
    "cancel it" said about a proposed booking is a refusal.
    """
    own = "book it" if action_type == "book" else "cancel it"
    other = "cancel it" if action_type == "book" else "book it"

    def whole(first: str, more: str) -> bool:
        pattern = rf"\W*(?:{first})(?:[\s,]+(?:{more}))*\W*"
        return re.fullmatch(pattern, message.replace("’", "'"), re.IGNORECASE) is not None

    if whole(f"{_AGREE}|{own}", f"please|{_AGREE}|{own}"):
        return True
    if whole(f"{_REFUSE}|{other}", f"thanks|thank you|please|{_REFUSE}|{other}"):
        return False
    return None


class State(TypedDict, total=False):
    patient_id: str
    session_id: str
    message: str
    session: dict
    patient: dict
    category: str
    plan: list[dict]
    # Reducers: each agent appends, so the mixed request keeps both answers in order.
    replies: Annotated[list[str], operator.add]
    citations: Annotated[list[dict], operator.add]
    agents: Annotated[list[str], operator.add]
    pending: dict | None
    offer: dict | None  # slots we just listed, so a bare "9:30" can be understood


def build_graph(llm, embedder, tracer: Tracer):
    name = clinic.CLINIC_NAME

    def load(state: State):
        session = memory.load_session(state["session_id"], state["patient_id"])
        if not session["messages"]:
            memory.begin_session(session, llm, tracer)
        return {"session": session, "patient": memory.load_patient(state["patient_id"])}

    def screen(state: State):
        pending = state["session"].get("pending")
        if pending and confirmation(state["message"], pending["type"]) is not None:
            return {"category": "confirmation"}
        context = memory.context_block(state["session"])
        return {"category": safety.classify(state["message"], context, llm, tracer)}

    def blocked(state: State):
        if state["category"] == "emergency":
            safety.escalate(state["patient_id"], state["session_id"], state["message"], tracer)
            reply = safety.emergency_reply()
        else:
            reply = safety.advice_reply()
        return {"replies": [reply], "agents": ["safety"], "pending": None}

    def confirm(state: State):
        action = state["session"]["pending"]
        if confirmation(state["message"], action["type"]) is False:
            return {"replies": ["Okay, I haven't changed anything."], "agents": ["booking"], "pending": None}
        tool = "book_appointment" if action["type"] == "book" else "cancel_appointment"
        try:
            with tracer.tool("booking", f"{tool} (confirmed)", dict(action)) as record:
                result = booking_tools.execute(state["patient_id"], action)
                record["output"] = result
        except ValueError as error:
            return {"replies": [str(error)], "agents": ["booking"], "pending": None}
        if action["type"] == "book":
            if action["doctor_id"] != "lab":
                memory.remember_fact(state["patient_id"], "preferred_doctor", action["doctor_id"])
            reply = f"Done. You're booked: {action['summary']}. Reference {result['appointment_id']}."
        else:
            reply = f"Done. I've cancelled {action['summary']}."
        return {"replies": [reply], "agents": ["booking"], "pending": None}

    def route(state: State):
        steps = supervisor.plan(
            state["message"],
            memory.context_block(state["session"]),
            state["session"].get("last_agents", []),
            llm,
            tracer,
        )
        update: dict = {"plan": steps, "pending": None}
        if not steps:
            greeting = welcome(state["patient"], booking_tools.my_appointments(state["patient_id"]))
            update.update(replies=[greeting], agents=["supervisor"])
        return update

    def task_for(state: State, agent: str) -> str | None:
        return next((s["task"] for s in state["plan"] if s["agent"] == agent), None)

    def run_faq(state: State):
        reply, citations = faq.run(
            task_for(state, "faq"),
            memory.context_block(state["session"]),
            llm,
            embedder,
            tracer,
            name,
        )
        return {"replies": [reply], "citations": citations, "agents": ["faq"]}

    def run_booking(state: State):
        message, session = state["message"], state["session"]
        picked = booking.pick_offered_slot(message, session.get("offer"), state["patient_id"], tracer)
        if picked:
            return {"replies": [picked[0]], "pending": picked[1], "agents": ["booking"]}
        appointments = booking_tools.my_appointments(state["patient_id"])
        doctor = memory.last_doctor(state["patient"], appointments)
        # Returning patient who named nobody: offer the same doctor before anything else.
        if (
            doctor
            and not session["messages"]
            and re.search(r"\b(book|appointment)\b", message, re.IGNORECASE)
            and not re.search(r"\b(cancel|reschedule|my appointments?)\b", message, re.IGNORECASE)
            and not clinic.find_doctors(message)
        ):
            seen = any(a["doctor_id"] == doctor.id for a in appointments)
            opener = "Last time you saw" if seen else "You usually prefer"
            tracer.add("booking", "step", "used_long_term_memory", doctor=doctor.id)
            return {"replies": [f"{opener} {doctor.name}. Same doctor?"], "agents": ["booking"]}
        facts = dict(state["patient"].get("facts", {}))
        if doctor:
            facts["last_doctor"] = doctor.id
        reply, pending, offer = booking.run(
            task_for(state, "booking"),
            memory.context_block(session),
            state["patient_id"],
            llm,
            tracer,
            name,
            ", ".join(f"{k}={v}" for k, v in facts.items()),
            message=message,
            earlier=tuple(m["text"] for m in session["messages"] if m["role"] == "user")[-2:],
        )
        return {"replies": [reply], "pending": pending, "offer": offer, "agents": ["booking"]}

    def remember(state: State):
        session = state["session"]
        session["messages"] = session["messages"] + [
            {"role": "user", "text": state["message"]},
            {"role": "assistant", "text": "\n\n".join(state["replies"])},
        ]
        session["pending"] = state.get("pending")
        session["offer"] = state.get("offer")
        session["last_agents"] = state["agents"]
        session["facts_extracted"] = False
        memory.summarise_if_long(session, llm, tracer)
        memory.save_session(session)
        return {}

    def after_safety(state: State) -> str:
        if state["category"] in ("emergency", "medical_advice"):
            return "blocked"
        return "confirm" if state["category"] == "confirmation" else "supervisor"

    def next_agent(state: State) -> str:
        wanted = [s["agent"] for s in state["plan"] if s["agent"] not in state.get("agents", [])]
        return wanted[0] if wanted else "remember"

    graph = StateGraph(State)
    for node, function in {
        "load": load,
        "safety": screen,
        "blocked": blocked,
        "confirm": confirm,
        "supervisor": route,
        "faq": run_faq,
        "booking": run_booking,
        "remember": remember,
    }.items():
        graph.add_node(node, function)
    graph.add_edge(START, "load")
    graph.add_edge("load", "safety")
    graph.add_conditional_edges("safety", after_safety, ["blocked", "confirm", "supervisor"])
    graph.add_edge("blocked", "remember")
    graph.add_edge("confirm", "remember")
    graph.add_conditional_edges("supervisor", next_agent, ["faq", "booking", "remember"])
    graph.add_conditional_edges("faq", next_agent, ["booking", "remember"])
    graph.add_edge("booking", "remember")
    graph.add_edge("remember", END)
    return graph.compile()


def welcome(patient: dict, appointments: list[dict]) -> str:
    doctor = memory.last_doctor(patient, appointments)
    hello = f"Hello! I'm the {clinic.CLINIC_NAME} assistant."
    if doctor and any(a["doctor_id"] == doctor.id for a in appointments):
        hello += f" Last time you saw {doctor.name}."
    return f"{hello} I can answer questions about the clinic and book or cancel appointments."
