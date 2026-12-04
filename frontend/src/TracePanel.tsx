import type { Appointment, TraceEvent, Turn } from "./api";

const LABEL: Record<TraceEvent["agent"], string> = {
  safety: "Safety",
  supervisor: "Supervisor",
  faq: "FAQ",
  booking: "Booking",
  memory: "Memory",
};

function show(value: unknown): string {
  if (Array.isArray(value)) return value.length ? value.join(" → ") : "none";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function describe(event: TraceEvent): string {
  if (event.kind === "llm") return `Model call · ${event.input_tokens} in, ${event.output_tokens} out`;
  if (event.kind === "tool") return event.name;
  const extras = Object.entries(event)
    .filter(([key]) => !["agent", "kind", "name"].includes(key))
    .map(([key, value]) => `${key.replaceAll("_", " ")} ${show(value)}`);
  return `${event.name.replaceAll("_", " ")}${extras.length ? `: ${extras.join(", ")}` : ""}`;
}

export default function TracePanel({ turn, appointments }: { turn?: Turn; appointments: Appointment[] }) {
  return (
    <aside className="side">
      <section aria-labelledby="appointments-title">
        <h2 id="appointments-title">Upcoming appointments</h2>
        {appointments.length === 0 && <p className="muted">None yet.</p>}
        <ul className="appointments">
          {appointments.map((a) => (
            <li key={a.appointment_id}>
              <strong>{a.doctor}</strong>
              <span>
                {a.day}, {a.time}
              </span>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="trace-title">
        <h2 id="trace-title">Agent trace</h2>
        {!turn && <p className="muted">Send a message to see which agents and tools run.</p>}
        {turn && (
          <>
            <p className="muted">
              {turn.usage.llm_calls} model calls · {turn.usage.input_tokens + turn.usage.output_tokens}{" "}
              tokens · {(turn.usage.latency_ms / 1000).toFixed(1)} s
            </p>
            <ol className="trace">
              {turn.trace.map((event, index) => (
                <li key={index} className={`${event.kind} ${event.ok === false ? "failed" : ""}`}>
                  <span className={`badge ${event.agent}`}>{LABEL[event.agent]}</span>
                  {event.kind === "tool" ? (
                    <details>
                      <summary>
                        <code>{event.name}</code>
                        <small>
                          {event.ok === false ? "failed" : "ok"} · {event.ms} ms
                        </small>
                      </summary>
                      <pre>{JSON.stringify({ input: event.input, output: event.output }, null, 2)}</pre>
                    </details>
                  ) : (
                    <span>{describe(event)}</span>
                  )}
                </li>
              ))}
            </ol>
          </>
        )}
      </section>
    </aside>
  );
}
