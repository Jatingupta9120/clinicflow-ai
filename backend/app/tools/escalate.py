import uuid
from datetime import UTC, datetime

from ..observability import log
from ..store import get_store


def escalate_to_human(patient_id: str, session_id: str, reason: str) -> dict:
    """Queue the conversation for a human. A real deployment would also page the front desk."""
    escalation_id = f"esc_{uuid.uuid4().hex[:8]}"
    get_store().put(
        "escalations",
        {
            "escalation_id": escalation_id,
            "patient_id": patient_id,
            "session_id": session_id,
            "reason": reason[:300],
            "created_at": datetime.now(UTC).isoformat(),
            "status": "open",
        },
    )
    log("escalation", escalation_id=escalation_id, session_id=session_id)
    return {"escalation_id": escalation_id, "status": "open"}
