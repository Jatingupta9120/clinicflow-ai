"""Chat in the terminal: python -m app.cli [--trace]"""

import argparse
import logging
import uuid

from . import auth, memory, rag, service
from .llm import get_llm
from .observability import Tracer, logger
from .store import get_store


def main() -> None:
    parser = argparse.ArgumentParser(description="ClinicFlow AI terminal chat")
    parser.add_argument("--patient", help="reuse a patient id to see long-term memory")
    parser.add_argument("--trace", action="store_true", help="show agents and tool calls")
    args = parser.parse_args()
    logger.setLevel(logging.WARNING)
    get_store().init()
    rag.init_schema()
    patient = args.patient or auth.new_patient()["patient_id"]
    session = uuid.uuid4().hex
    print(f"Patient {patient}. Type 'new' for a new session, 'quit' to exit.\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            message = "quit"
        if message.lower() in ("quit", "exit", "new"):
            memory.extract_long_term(memory.load_session(session, patient), get_llm(), Tracer())
            if message.lower() != "new":
                break
            session = uuid.uuid4().hex
            print("-- new session --\n")
            continue
        if not message:
            continue
        try:
            turn = service.chat(patient, session, message)
        except Exception as error:
            print(f"Error: {error}\n")
            continue
        if args.trace:
            for event in turn.trace:
                if event["kind"] != "llm":
                    detail = {k: v for k, v in event.items() if k not in ("agent", "kind", "name", "output")}
                    print(f"  [{event['agent']}] {event['name']} {detail}")
        print(f"Assistant: {turn.reply}\n")
        for c in turn.citations:
            page = f", page {c['page']}" if c["page"] else ""
            print(f"  [{c['n']}] {c['title']} / {c['section']}{page}")


if __name__ == "__main__":
    main()
