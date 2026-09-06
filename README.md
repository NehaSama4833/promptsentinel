# PromptSentinel

A reverse-proxy security layer ("WAF for LLMs") that inspects prompts and RAG
context on the way in, and responses on the way out, before they reach or
leave an LLM backend (Bedrock first, OpenAI-compatible pluggable later).

## Status: Phase 9 (containerization) complete - all 10 phases done, live-verified

**Confirmed working end-to-end on real Docker Desktop, not just built:**
`docker compose up` brought up all three containers healthy, all 98 tests
passed *inside* the running container, `/health` and `/v1/policy`
responded correctly (the latter proving real communication with
LocalStack/DynamoDB), and `scripts/build_semantic_index.py` successfully
downloaded the real embedding model and populated a real OpenSearch index.

- FastAPI app with `/health`, `/v1/proxy`, `/v1/policy`, and
  `/v1/audit/{request_id}` endpoints
- Full detection core, now genuinely all wired together: classifier +
  rules engine + **semantic pre-filter** (built in Phase 3, but not
  actually connected to the live proxy until this phase - it needed
  OpenSearch, which only gets containerized here), combined by the
  scorer into allow/redact/block, scored against a DynamoDB-backed
  policy rather than hardcoded thresholds.
- **Benchmark result (Phase 2, deepset/prompt-injections, 116 examples):
  67% accuracy, 100% precision, 37% recall** with classifier + rules
  alone (semantic filter not yet re-benchmarked against this dataset,
  though it's now live in the actual request path).
- **`POST /v1/proxy`** - classifies + rule-scans + semantic-checks the
  prompt, scores it, scans any `context_documents` for indirect injection
  (with all three signals too), plants a canary token, checks the
  response for leaks, logs the decision, returns a `request_id`.
- **Containerization (Phase 9, new):** `docker compose up --build` now
  brings up the whole stack - the app, LocalStack (DynamoDB for policy +
  audit), and OpenSearch (semantic pre-filter index) - with healthchecks
  so the app waits for its dependencies to actually be ready before
  starting, and a persistent volume for the downloaded HF models so they
  survive container restarts. The Dockerfile now also copies `scripts/`
  and `data/` and installs the `eval` extras, so `run_benchmark.py`,
  `diagnose_missed.py`, and `build_semantic_index.py` all work inside the
  container.
- Pluggable backend interface (`backends/base.py`): `BedrockBackend`
  (real) is the target; `OpenAICompatibleBackend` is a stub for later.
- 98 unit + integration tests passing (5 new, proving the semantic filter
  is genuinely wired into both the direct-prompt path and the RAG
  document-scanning path, not just sitting in the codebase unused).

## Docker troubleshooting notes (learned the hard way)

If `docker compose up --build` fails, these are real issues encountered
getting this project running, in the order you're likely to hit them:

- **"unexpected EOF" during image pull** - just a dropped connection on a
  large image download (OpenSearch is ~1GB). Retry, or `docker pull
  <image>` each image separately first so a drop doesn't waste a whole
  combined operation.
- **500 Internal Server Error / "check if the server supports the
  requested API version"** - Docker Desktop's engine got into a broken
  state (often after a very long build). Full quit (not just restart) via
  the system tray icon, or as a last resort, restart the whole computer.
- **Docker eating tons of disk space** - Docker's virtual disk
  (`docker_data.vhdx` under `AppData\Local\Docker\wsl` on Windows) only
  grows, never automatically shrinks. If you're low on space, quit Docker
  Desktop completely, delete that one file, and let Docker recreate it
  fresh on next launch (you'll lose all local images/containers, which is
  fine - `docker compose up --build` just rebuilds them).
- **pip pulling gigabytes of CUDA/GPU packages** - `pip install torch`
  grabs the GPU build by default even with no GPU present. The Dockerfile
  now installs the CPU-only build explicitly first
  (`--index-url https://download.pytorch.org/whl/cpu`) to avoid this.
- **OpenSearch container exits immediately with "No custom admin password
  found"** - OpenSearch 2.12+ requires `OPENSEARCH_INITIAL_ADMIN_PASSWORD`
  to be set even when `plugins.security.disabled=true` is also set. It's
  already in docker-compose.yml now, just noting why it's there.
- **`docker compose exec app pytest` says "No module named pytest"** -
  the Dockerfile installs `dev` extras now; if you're on an older image
  built before this fix, `docker compose exec app pip install pytest
  pytest-asyncio pytest-cov "moto[dynamodb]"` gets you unblocked without a
  full rebuild.

## Running the full stack with Docker

```bash
cp .env.example .env
docker compose up --build -d
docker compose ps          # wait until all three show "healthy"
```

Build the semantic index (one-time, needs internet access - downloads
the embedding model and populates OpenSearch):

```bash
docker compose exec app python scripts/build_semantic_index.py
```

Run the full test suite inside the container, as a final sanity check
that the containerized environment itself is healthy:

```bash
docker compose exec app python -m pytest tests/unit tests/integration -v
```

Try the endpoints (the `/v1/policy` and `/v1/audit` endpoints work fully
against the containerized LocalStack; `/v1/proxy` will reach the
classifier and semantic filter fine, but the final backend call needs
*your own* real AWS Bedrock credentials and region access to actually
succeed - that boundary is expected, not a bug):

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/policy
curl -X POST http://localhost:8000/v1/proxy \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What does this document say about pricing?"}'
```

Shut it down:

```bash
docker compose down          # stop containers, keep volumes (models, data)
docker compose down -v       # also wipe volumes for a totally clean slate
```

## Local dev (without Docker)

```bash
pip install -e ".[dev,eval]"
uvicorn promptsentinel.main:app --reload
pytest tests/unit tests/integration -v
```

## Running the benchmark / diagnostics directly (needs real internet access)

```bash
python scripts/run_benchmark.py       # accuracy/precision/recall/F1 report
python scripts/diagnose_missed.py     # shows which examples got missed
python scripts/build_semantic_index.py  # needs a running OpenSearch too
```

## Roadmap

All 10 phases (0-9) complete. Natural next steps beyond the original
plan: re-run the benchmark with the semantic filter now live to measure
the accuracy improvement over the 67% baseline; fine-tune the classifier
per the original spec's "fine-tuning would slot in here" note; add the
OpenAI-compatible backend; make audit logging fire-and-forget instead of
synchronous.
