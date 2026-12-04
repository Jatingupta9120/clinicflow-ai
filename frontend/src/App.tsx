import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  type Appointment,
  endSession,
  forgetPatient,
  getMe,
  sendMessage,
  setApiKey,
  type Turn,
} from "./api";
import TracePanel from "./TracePanel";

interface Message {
  role: "user" | "assistant";
  text: string;
  turn?: Turn;
}

const EXAMPLES = [
  "What are your hours on Saturday?",
  "Do you do blood tests, and can I book one Friday?",
  "Book me with Dr. Sharma next Tuesday morning",
  "I have chest pain",
];

const newSessionId = () => crypto.randomUUID();

export default function App() {
  const [sessionId, setSessionId] = useState(newSessionId);
  const [messages, setMessages] = useState<Message[]>([]);
  const [greeting, setGreeting] = useState("");
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [needsKey, setNeedsKey] = useState(false);
  const end = useRef<HTMLDivElement>(null);

  const report = useCallback((cause: unknown) => {
    if (cause instanceof ApiError && cause.status === 401) {
      // A wrong API key asks for a new one; a stale patient token (rotated secret) starts over.
      if (cause.message.includes("API key")) setNeedsKey(true);
      else forgetPatient();
    }
    const text = cause instanceof Error ? cause.message : "Something went wrong.";
    setError(text.includes("API key") ? "Enter the demo password (not a Groq or Gemini key)." : text);
  }, []);

  const refresh = useCallback(async () => {
    try {
      const me = await getMe();
      setGreeting(me.greeting);
      setAppointments(me.appointments);
      setError("");
    } catch (cause) {
      report(cause);
    }
  }, [report]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [messages, busy]);

  async function send(text: string) {
    const message = text.trim();
    if (!message || busy) return;
    setBusy(true);
    setError("");
    setDraft("");
    setMessages((all) => [...all, { role: "user", text: message }]);
    try {
      const turn = await sendMessage(sessionId, message);
      setMessages((all) => [...all, { role: "assistant", text: turn.reply, turn }]);
      await refresh();
    } catch (cause) {
      // Give the message back so it can be retried.
      setMessages((all) => all.slice(0, -1));
      setDraft(message);
      report(cause);
    } finally {
      setBusy(false);
    }
  }

  function startOver() {
    // Saving long-term memory needs a model call, so don't make the patient wait for it.
    if (messages.length) void endSession(sessionId).then(refresh).catch(report);
    setSessionId(newSessionId());
    setMessages([]);
    setError("");
    void refresh();
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void send(draft);
  }

  function saveKey(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    // Forgive pasted spaces, quotes or the whole "API_KEY=..." line.
    const typed = String(new FormData(event.currentTarget).get("key") ?? "");
    setApiKey(typed.trim().replace(/^API_KEY=/, "").replace(/^["']|["']$/g, ""));
    setNeedsKey(false);
    void refresh();
  }

  const lastTurn = messages.findLast((m) => m.turn)?.turn;
  const awaiting = messages.at(-1)?.turn?.pending_action;

  return (
    <div className="app">
      <header>
        <div>
          <h1>ClinicFlow AI</h1>
          <p>Greenfield Family Clinic · fictional demo, not for real medical use</p>
        </div>
        <button type="button" className="ghost" onClick={startOver} disabled={busy}>
          New chat
        </button>
      </header>

      <main className="chat">
        <div className="messages" role="log" aria-live="polite">
          {greeting && <div className="bubble assistant">{greeting}</div>}
          {messages.length === 0 && (
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} type="button" onClick={() => void send(example)} disabled={busy}>
                  {example}
                </button>
              ))}
            </div>
          )}
          {messages.map((m, index) => (
            <div key={index} className={`bubble ${m.role} ${m.turn?.category ?? ""}`}>
              {m.text}
              {!!m.turn?.citations.length && (
                <ul className="citations">
                  {m.turn.citations.map((c) => (
                    <li key={c.n}>
                      <details>
                        <summary>
                          [{c.n}] {c.title}
                          {c.section && ` · ${c.section}`}
                          {c.page && ` · page ${c.page}`}
                        </summary>
                        <p>{c.snippet}</p>
                      </details>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ))}
          {awaiting && !busy && (
            <div className="confirm">
              <button type="button" onClick={() => void send("yes")}>
                {awaiting.type === "book" ? "Yes, book it" : "Yes, cancel it"}
              </button>
              <button type="button" className="ghost" onClick={() => void send("no")}>
                No
              </button>
            </div>
          )}
          {busy && <div className="bubble assistant muted">Working…</div>}
          <div ref={end} />
        </div>

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {needsKey ? (
          <form className="composer" onSubmit={saveKey}>
            <input name="key" type="password" aria-label="Demo password" placeholder="Demo password" required />
            <button type="submit">Save key</button>
          </form>
        ) : (
          <form className="composer" onSubmit={submit}>
            <input
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              aria-label="Your message"
              placeholder="Ask a question or book an appointment"
              maxLength={2000}
              autoFocus
            />
            <button type="submit" disabled={busy || !draft.trim()}>
              Send
            </button>
          </form>
        )}
      </main>

      <TracePanel turn={lastTurn} appointments={appointments} />
    </div>
  );
}
