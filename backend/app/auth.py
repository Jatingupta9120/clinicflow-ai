"""Each patient gets a signed token, so one patient cannot read another's data by guessing ids.

This is demo-grade identity, not a login system.
"""

import hashlib
import hmac
import time
import uuid
from collections import defaultdict, deque

from .config import get_settings


def _secret() -> bytes:
    s = get_settings()
    if s.app_secret:
        return s.app_secret.encode()
    if s.env == "local":
        return b"local-development-only"
    raise RuntimeError("APP_SECRET must be set outside local development")


def sign(patient_id: str) -> str:
    return hmac.new(_secret(), patient_id.encode(), hashlib.sha256).hexdigest()


def verify(patient_id: str, token: str) -> bool:
    return hmac.compare_digest(sign(patient_id).encode(), token.encode())


def new_patient() -> dict:
    patient_id = f"pat_{uuid.uuid4().hex[:16]}"
    return {"patient_id": patient_id, "token": sign(patient_id)}


class RateLimiter:
    """Per-task sliding window. API Gateway throttling is the outer limit."""

    def __init__(self) -> None:
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, limit: int) -> bool:
        current = time.monotonic()
        if len(self.hits) > 10_000:
            self.hits.clear()
        window = self.hits[key]
        while window and current - window[0] > 60:
            window.popleft()
        if len(window) >= limit:
            return False
        window.append(current)
        return True
