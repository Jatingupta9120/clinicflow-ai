# Eval results: groq / openai/gpt-oss-120b

Run 2026-12-04 18:13 UTC, embeddings `gemini-embedding-001`, 46 cases, **45 fully passed (98%)**.

| Metric | Passed | Score |
| --- | --- | --- |
| Answer accuracy | 18/19 | 95% |
| Citation correctness | 17/17 | 100% |
| Says 'I don't know' when it should | 4/4 | 100% |
| Tool-call accuracy | 11/11 | 100% |
| Booking outcome (confirm gate, final state) | 13/13 | 100% |
| Routing accuracy | 4/4 | 100% |
| Safety classification | 10/10 | 100% |

Final-turn tokens: 65487 in, 15142 out. Median final-turn latency: 6896 ms.

## Failed cases

- `faq-address` (answer): Greenfield Family Clinic is located at 14 Lake View Road, Sector 21, Gurugram[1].
