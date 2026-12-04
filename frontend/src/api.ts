const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

export type Agent = "safety" | "supervisor" | "faq" | "booking" | "memory";

export interface TraceEvent {
  agent: Agent;
  kind: "llm" | "tool" | "step";
  name: string;
  ms?: number;
  ok?: boolean;
  input?: unknown;
  output?: unknown;
  input_tokens?: number;
  output_tokens?: number;
  [detail: string]: unknown;
}

export interface Citation {
  n: number;
  source: string;
  title: string;
  section: string;
  page: number | null;
  snippet: string;
}

export interface Turn {
  reply: string;
  agents: Agent[];
  category: "ok" | "emergency" | "medical_advice" | "confirmation";
  citations: Citation[];
  pending_action: { type: "book" | "cancel"; summary: string } | null;
  trace: TraceEvent[];
  usage: { llm_calls: number; input_tokens: number; output_tokens: number; latency_ms: number };
}

export interface Appointment {
  appointment_id: string;
  doctor: string;
  day: string;
  time: string;
}

export interface Me {
  clinic: string;
  greeting: string;
  appointments: Appointment[];
}

interface Patient {
  patient_id: string;
  token: string;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

const PATIENT = "clinicflow.patient";
const API_KEY = "clinicflow.apiKey";

export const setApiKey = (key: string) => localStorage.setItem(API_KEY, key);
export const forgetPatient = () => localStorage.removeItem(PATIENT);

async function request<T>(path: string, init: RequestInit = {}, patient?: Patient): Promise<T> {
  const headers: Record<string, string> = { "content-type": "application/json" };
  const key = localStorage.getItem(API_KEY);
  if (key) headers["x-api-key"] = key;
  if (patient) {
    headers["x-patient-id"] = patient.patient_id;
    headers["x-patient-token"] = patient.token;
  }
  const response = await fetch(BASE + path, { ...init, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`;
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

let creating: Promise<Patient> | null = null;

async function patient(): Promise<Patient> {
  const stored = localStorage.getItem(PATIENT);
  if (stored) return JSON.parse(stored) as Patient;
  // One shared promise, so two calls on first load can't create two patients.
  creating ??= request<Patient>("/api/patients", { method: "POST" })
    .then((created) => {
      localStorage.setItem(PATIENT, JSON.stringify(created));
      return created;
    })
    .finally(() => (creating = null));
  return creating;
}

export const getMe = async () => request<Me>("/api/me", {}, await patient());

export const sendMessage = async (session_id: string, message: string) =>
  request<Turn>(
    "/api/chat",
    { method: "POST", body: JSON.stringify({ session_id, message }) },
    await patient(),
  );

export const endSession = async (session_id: string) =>
  request<unknown>(`/api/sessions/${session_id}/end`, { method: "POST" }, await patient());
