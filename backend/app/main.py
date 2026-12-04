"""FastAPI routes."""

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import auth, clinic, memory, rag, service
from .config import get_settings
from .graph import welcome
from .llm import LLMError, get_llm
from .observability import Tracer, log
from .store import get_store
from .tools import booking

SESSION_ID = r"^[A-Za-z0-9_-]{8,64}$"
limiter = auth.RateLimiter()


@asynccontextmanager
async def lifespan(_: FastAPI):
    auth.sign("startup-check")  # fail fast if APP_SECRET is missing
    get_store().init()
    try:
        rag.init_schema()
    except Exception as error:  # booking still works if the vector database is briefly away
        log("schema_init_failed", error=str(error))
    yield


app = FastAPI(title="ClinicFlow AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type", "x-api-key", "x-patient-id", "x-patient-token"],
)


def throttle(request: Request, x_api_key: str = Header(default="")) -> None:
    settings = get_settings()
    if settings.api_key and not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "Missing or wrong API key")
    # Forwarding headers are client-controlled unless our proxy is configured to overwrite one.
    address = request.headers.get(settings.client_ip_header, "") if settings.client_ip_header else ""
    address = address or (request.client.host if request.client else "?")
    if not limiter.allow(address, settings.rate_limit_per_minute):
        raise HTTPException(429, "Too many requests. Please wait a minute.")


def current_patient(
    _: None = Depends(throttle),
    x_patient_id: str = Header(default=""),
    x_patient_token: str = Header(default=""),
) -> str:
    if not x_patient_id or not auth.verify(x_patient_id, x_patient_token):
        raise HTTPException(401, "Unknown patient")
    return x_patient_id


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    message: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/patients", dependencies=[Depends(throttle)])
def create_patient() -> dict:
    return auth.new_patient()


@app.get("/api/me")
def me(patient_id: str = Depends(current_patient)) -> dict:
    patient = memory.load_patient(patient_id)
    return {
        "clinic": clinic.CLINIC_NAME,
        "greeting": welcome(patient, booking.my_appointments(patient_id)),
        "facts": patient.get("facts", {}),
        "appointments": booking.upcoming(patient_id),
    }


@app.post("/api/chat")
def chat(body: ChatRequest, patient_id: str = Depends(current_patient)) -> dict:
    try:
        turn = service.chat(patient_id, body.session_id, body.message.strip())
    except memory.SessionOwnershipError as error:
        raise HTTPException(403, str(error)) from error
    except LLMError as error:
        log("llm_error", error=str(error))
        raise HTTPException(502, "The assistant is unavailable right now. Please try again.") from error
    return vars(turn)


@app.post("/api/sessions/{session_id}/end")
def end_session(session_id: str, patient_id: str = Depends(current_patient)) -> dict:
    try:
        session = memory.load_session(session_id, patient_id)
    except memory.SessionOwnershipError as error:
        raise HTTPException(403, str(error)) from error
    if not session["messages"]:
        return {"saved": {}}
    session["pending"] = None
    return {"saved": memory.extract_long_term(session, get_llm(), Tracer())}
