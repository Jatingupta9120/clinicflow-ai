# ClinicFlow AI

A multi-agent assistant for a clinic: it answers patient questions from the clinic's own documents with
citations, and books or cancels appointments. Python, FastAPI, LangGraph, React and TypeScript, built to
run on AWS (Bedrock, DynamoDB, S3, Lambda, ECS Fargate, API Gateway, CloudWatch).

> Greenfield Family Clinic and its doctors are fictional. This is a demo, not a medical device.

**Live demo:** https://clinicflow-ai-liart.vercel.app (asks for a demo password; the first request after
a quiet spell can take about a minute while the free server wakes).

**Status:** hosted on free tiers (Vercel, Render, Neon, Groq, Gemini) and tested locally. The AWS templates pass `cfn-lint` but **have never been deployed**, and no
call has been made to real Bedrock.

## Architecture

```mermaid
flowchart LR
  UI[React UI] --> GW[API Gateway] -->|VPC link| S
  subgraph Fargate[ECS Fargate: FastAPI + LangGraph]
    S[Safety] --> SUP[Supervisor] --> FAQ[FAQ agent]
    SUP --> BOOK[Booking agent]
  end
  S & SUP & FAQ & BOOK --> BR[Bedrock: Claude + Titan]
  FAQ --> PG[(Postgres + pgvector)]
  BOOK & S --> DDB[(DynamoDB)]
  S3[S3 documents] --> L[Lambda ingestion] --> PG
  Fargate & L --> CW[CloudWatch]
```

| Agent | Job | Tools |
| --- | --- | --- |
| Safety | Runs first. Stops emergencies and requests for medical advice | `escalate_to_human` |
| Supervisor | Chooses which specialists run, in what order | `route` |
| FAQ | Answers only from clinic documents, with checked citations | `search_clinic_docs` |
| Booking | Slots, bookings, cancellations | `check_availability`, `book_appointment`, `cancel_appointment`, `get_my_appointments` |

## Run it on your machine (no AWS account)

Needs Docker, Python 3.13+, Node 22+ and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2 && ollama pull mxbai-embed-large
docker compose up -d --wait                    # Postgres + pgvector, DynamoDB Local
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements-dev.txt
cp .env.example .env && set -a && source .env && set +a
cd backend
../.venv/bin/python -m app.ingest ../sample_docs
../.venv/bin/python -m app.cli --trace         # chat in the terminal
../.venv/bin/uvicorn app.main:app --port 8000  # or serve the API
```

In a second terminal: `cd frontend && npm install && npm run dev`, then open http://localhost:5173.

To use Bedrock from your laptop, run `aws configure`, switch the two provider lines in `.env`, and
ingest again (vectors from different embedding models are kept apart).

## Test

```bash
.venv/bin/pytest -q backend/tests                      # needs `docker compose up -d` for search tests
.venv/bin/python backend/evals/run_evals.py            # 46 cases against the configured model
.venv/bin/python backend/evals/run_evals.py --rules-only
.venv/bin/ruff check . && .venv/bin/cfn-lint infra/*.yaml
```

The tests use a scripted model, so they check the code, not model quality. The evals measure quality.
AWS request shapes are checked against botocore's service definitions with `Stubber`; DynamoDB and S3
are simulated with `moto`.

## Eval scores

These are **local development scores** (Ollama `llama3.2`, a 3B model, on CPU), on 46 cases. They do not
say how the Bedrock setup will perform; run the evals there before quoting any number.

| Metric | First full run | After fixes |
| --- | --- | --- |
| Cases fully passed | 35/46 (76%) | 38/46 (83%) |
| Answer accuracy | 17/19 | 17/19 |
| Citation correctness | 16/17 | 16/17 |
| Says "I don't know" when it should | 4/4 | 4/4 |
| Tool-call accuracy | 6/11 | 7/11 |
| Booking outcome (confirm gate, final state) | 9/13 | 11/13 |
| Routing accuracy | 4/4 | 4/4 |
| Safety classification | 8/10 | 9/10 |

The three cases gained (two cancellations, one poisoning emergency) were fixed *after* seeing them fail,
so the second column is not an independent measurement. The remaining failures, including one missed
medical-advice request, are listed in [the results file](backend/evals/results/ollama-llama3.2.md).
Tool-call scores measure the whole system, including the code that corrects the model's arguments.

## Design decisions

**The model proposes, code disposes.**
- No write without a yes. `book_appointment` and `cancel_appointment` only create a pending action. Code
  executes it after a whole-message "yes". "Cancel it" said about a proposed booking counts as no.
- The model never supplies the patient id; it comes from the signed request.
- No double booking: a DynamoDB transaction takes a lock row for the doctor's slot and one for the patient.
- The patient's own words override the model's guess for the doctor and for days such as "next Tuesday".
- A cancellation is refused unless the patient actually asked to cancel.
- Text claiming something was booked or cancelled is blocked unless code did it.
- An FAQ answer without a valid citation is retried once, then replaced with "I don't know".

**Safety in two layers.** Keyword rules catch common emergencies without any model call, so they work when
the model is down. The model screens everything the rules pass. Neither layer is complete.

**Memory.** Short-term: the last 8 messages (`sessions`, 24-hour TTL). Older turns are summarised once the
session passes 12. Long-term: preferred doctor, language and time of day, saved when a session ends or
when the next one starts. Only allowlisted fields the patient actually said are kept, never symptoms.

**Search.** Vector search and Postgres full-text search, merged with reciprocal rank fusion, then
reranked. The default reranker scores word overlap; `RERANKER=bedrock` uses the Bedrock Rerank API (set
`BEDROCK_RERANK_MODEL_ARN` and grant `bedrock:Rerank`).

**Model.** Calls use the Converse API. The default is `global.anthropic.claude-opus-4-6-v1`, because
Anthropic's [bedrock-runtime model table](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy#api-model-ids)
lists it, while newer Opus, Sonnet and Haiku releases are documented for other APIs.
`global.anthropic.claude-haiku-4-5-20251001-v1:0` is much cheaper. To change it, set `BEDROCK_MODEL_ID`
(and `BEDROCK_BASE_MODEL_ID` for IAM) and rerun the evals.

**No load balancer.** An ALB bills by the hour even with zero tasks. API Gateway reaches the task through
a VPC link and Cloud Map instead.

## Deploy for free (no AWS)

The same app on free tiers. **This is how the live demo runs.** Check
each provider's current limits; they change, and a chat turn makes several model calls. Use only
fictional data.

| Job | Service |
| --- | --- |
| Model | Groq (`LLM_PROVIDER=groq`) or Gemini |
| Embeddings | Gemini |
| Documents and records (`STORAGE=postgres`) | Neon |
| API | Render (sleeps when idle, so the first request is slow) |
| Web page | Vercel |
| Document ingestion and CI | GitHub Actions |

1. Push this repository to GitHub.
2. Create a Neon project and copy its connection string. Get a Groq key and a Google AI Studio key.
3. Load the documents once: copy `.env.free.example` to `.env.free`, fill it in, then
   `set -a; source .env.free; set +a; cd backend && ../.venv/bin/python -m app.ingest ../sample_docs`
4. Render: New > Blueprint > this repository (`render.yaml`). Enter the secrets it asks for.
5. Vercel: import the repository, root directory `frontend`, set `VITE_API_URL` to the Render address.
6. Put the Vercel address into Render's `CORS_ORIGINS`.
7. Optional: in GitHub add the secrets `DATABASE_URL` and `GEMINI_API_KEY` and the variable
   `FREE_HOSTING=true`, so pushed documents are ingested. Deleted files are not removed automatically.

Score the hosted model with `python backend/evals/run_evals.py` under the same environment. Behind Render's proxy all
visitors share one rate limit unless `CLIENT_IP_HEADER` names a header the proxy is known to overwrite.

## Deploy to AWS

1. **Budget first:** `scripts/create_budget.sh you@example.com 10`
2. In the Bedrock console (use `us-east-1` to start), make sure you have access to the Claude model and
   Titan Text Embeddings v2. Anthropic models may ask for a one-time use-case form.
3. Create a Postgres database with pgvector that is reachable over TLS (Neon has a free tier). RDS also
   works, but then Lambda and ECS need VPC networking that these templates do not set up.
4. Store secrets: `DATABASE_URL='postgresql://...?sslmode=require' scripts/put_parameters.sh`
5. Create the repositories and roles:
   ```bash
   aws cloudformation deploy --stack-name clinicflow-bootstrap --template-file infra/bootstrap.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameter-overrides GitHubRepo=OWNER/clinicflow-ai
   aws cloudformation describe-stacks --stack-name clinicflow-bootstrap --query 'Stacks[0].Outputs'
   ```
6. In GitHub, create an environment named `production` and add these repository variables:
   `AWS_REGION`, `AWS_DEPLOY_ROLE_ARN`, `AWS_CFN_ROLE_ARN`, `VPC_ID`, `SUBNET_IDS` (comma separated,
   public subnets in two zones). Optional: `ALARM_EMAIL`, `CORS_ORIGINS`, `DESIRED_COUNT`,
   `BEDROCK_MODEL_ID`, `BEDROCK_BASE_MODEL_ID`, `EVAL_MIN` (default 0.85).
7. Release: `git tag v1.0.0 && git push origin v1.0.0`. The pipeline tests, runs the evals on Bedrock,
   builds, pushes to ECR and deploys.
8. Upload documents: `aws s3 cp sample_docs/ s3://BUCKET/ --recursive` (bucket name is a stack output).
9. Frontend: deploy `frontend/` to Vercel with `VITE_API_URL` set to the `ApiUrl` output. Then set
   `CORS_ORIGINS` to the site's URL and rerun the workflow for the same tag.

**Roll back:** run the `ci-deploy` workflow manually with an older tag. Its images are reused.

## Cost

- Fargate (0.5 vCPU, 1 GB) plus a public IPv4 address is roughly $0.03 per hour in us-east-1, about $22 a
  month if left running. `scripts/scale.sh 0` after a demo, `scripts/scale.sh 1` before one. A later
  deploy resets the count to `DESIRED_COUNT`.
- The Cloud Map private zone costs about $0.50 a month while the stack exists.
- Bedrock bills per token, and one chat turn usually makes several model calls. Each eval run on Bedrock
  also costs money, and the pipeline runs one for every new tag.
- A budget alert warns you; it does not stop spending. Check current prices before relying on these.

## Known limits

- Identity is a signed anonymous patient token, not a login. Do not use it with real patient data.
- API Gateway cuts requests off at 30 seconds, and responses are not streamed. A slow model on a
  multi-agent turn could hit this.
- The error-rate alarm covers requests that reach the app, not API Gateway or task outages.
- Scanned PDFs need OCR before ingestion.
- Emergency rules cover English and a few Hinglish phrases only.
- Clinic hours for booking are defined in `backend/app/clinic.py`, separate from the documents.

## Layout

```
backend/app/       FastAPI routes, LangGraph graph, agents, tools, memory, search
backend/evals/     golden set and run_evals.py
backend/tests/     pytest suite
ingestion/         S3 -> Lambda handler
frontend/          React + TypeScript chat with the agent trace panel
infra/             CloudFormation: bootstrap.yaml, app.yaml
scripts/           budget, secrets, scaling
```
