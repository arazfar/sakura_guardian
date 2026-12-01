# Sakura Guardian —「探す時間ゼロ」AI

A local, client-isolated knowledge-graph and document-search prototype for the
「探す時間ゼロ」AI use case. Ask a natural-language Japanese question and get a
synthesized answer, decisions, cautions, next actions, and clickable evidence
from emails, minutes, chats, specifications, and memos.

The bearer token selects exactly one client database. Role filtering happens in
SQLite **before** retrieval and before any evidence is sent for synthesis. The
answer service uses `deepseek-ai/deepseek-v4.1-flash-1017` through the
OpenAI-compatible [ai& API](https://docs.aiand.com/). The API key remains
server-side and is never included in browser assets, tokens, URLs, or responses.

## Run the end-to-end demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --frozen --group dev
export AIAND_API_KEY='sk-your-aiand-key'
uv run --frozen sakura-guardian demo run
```

Open the printed loopback URL. The command checks the key, creates fresh private
credentials, seeds both client workspaces, builds both legacy graphs and both
document knowledge graphs, warms the embedder, and starts FastAPI. No browser
token setup, frontend build, or external web assets are needed. Internet access
is required for ai& synthesis. The first default launch also downloads the local
Japanese embedding model (about 165 MB) once; later launches use its cache.

For a faster lexical-only rehearsal without that download, use the same backend
for the whole command:

```sh
EMBED_BACKEND=hash uv run --frozen sakura-guardian demo run
```

Every launch ignores `SAKURA_DATA_DIR` and `--data-dir`, uses a private temporary
root, and removes it on Ctrl+C. If the port is occupied, the command exits
without printing a URL; stop that process or add `--port 8765`.

### 90-second presenter path

The demo starts in Acme with **「架空商事案件の納期は？」** already running.

| Time | Presenter path |
| --- | --- |
| 0–30 sec | Point out the latest proposed delivery date, **2027-03-01**, the cited email, and the cautions. The answer distinguishes the earlier agreement from the later change request—and does not invent customer acceptance. |
| 30–50 sec | Click a citation number. Expand **EML-20261118-01** and **MIN-20261110-01** to compare the change email with the original minutes. |
| 50–65 sec | Ask **顧客の電源要件は？**. Open the specification evidence for `単相200V 30A`, rack, power, and unresolved items. |
| 65–80 sec | Ask **値引き率は？** as 営業 or 技術: the manager-only memo is unavailable. Switch to 管理職 and repeat: the answer and its evidence become available. |
| 80–90 sec | Click **Present Harbor**. The Acme-specific question has no Acme evidence. Return to Acme or open **グラフを見る** for the original project/person graph demonstration. |

The role selector is intentionally a **fictional-demo filter**, not a production
identity or entitlement system. Production deployments must bind role grants to
verified identities server-side.

### Packaged realistic seed data

Acme contains six fictional Japanese documents:

- `MIN-20261110-01`: meeting minutes with the original date, decisions, owners,
  and deadlines.
- `EML-20261118-01`: a later email changing the delivery date and installation
  schedule.
- `SPC-20261105-01`: GPU server specification and unresolved requirements.
- `CHT-20261119-01`: power-capacity and delivery follow-up chat.
- `EML-20261112-02`: an unrelated distractor email.
- `MEM-20261120-01`: manager-only pricing guidance.

Harbor has a distinct network-upgrade memo, so identical questions cannot return
Acme data. These are packaged runtime assets under
`src/sakura_guardian/demo_corpus/`, and the tests use the same corpus rather than
a disconnected fixture copy.

## Persistent local setup

The default data root is `~/.local/share/sakura-guardian`. To override it:

```sh
export SAKURA_DATA_DIR="$HOME/.local/share/sakura-guardian"
export AIAND_API_KEY='sk-your-aiand-key'
```

Seed and build the persistent demo:

```sh
uv run --frozen sakura-guardian credentials create --quiet
uv run --frozen sakura-guardian demo seed
uv run --frozen sakura-guardian build acme
uv run --frozen sakura-guardian build harbor
uv run --frozen python -m kb.ingest \
  --root "$SAKURA_DATA_DIR/documents" \
  --data "$SAKURA_DATA_DIR/knowledge"
uv run --frozen sakura-guardian serve
```

Open **http://127.0.0.1:8000** and paste an operator token:

```sh
uv run --frozen sakura-guardian credentials show acme
```

The flat `sources/<client>` folders hold legacy project-brief JSON. Recursive
`documents/<client>` folders hold Markdown documents with YAML front matter.
Their separate databases are `databases/<client>.sqlite3` and
`knowledge/<client>.sqlite`; client scope never comes from a query parameter,
header, or filename. If `EMBED_BACKEND` or the embedding model changes, rebuild
the knowledge graphs and use the same configuration for ingestion and serving.

## Read APIs

- `POST /knowledge/answer` with `{"question": "...", "role": "営業"}` retrieves
  16 role-filtered candidates, asks DeepSeek for strict JSON, rejects or removes
  statements without supplied evidence, and returns only cited sources. `Cache-Control`
  is `no-store`; questions stay out of URLs.
- `GET /knowledge/search?q=...&role=...&k=8` exposes the reviewed hybrid retrieval
  path for diagnostics (`k` is capped at 25). The static debug page remains at
  `/knowledge/ui/`; the main product UI is `/`.
- `GET /search?q=...` and `GET /nodes/{id}/neighbors` retain the original typed
  project/person graph reads.

Missing/invalid bearer tokens return 401. Unknown roles and invalid requests
return 422. Missing databases, embedder mismatches, and unavailable synthesis
return generic 503 responses without exposing local paths, provider bodies, or
secrets. When retrieval has no evidence, the server returns a deterministic
“not found” response without making a generation call.

## Tests

```sh
uv run --frozen pytest -m 'not model'
uv run --frozen pytest  # also tests the real local embedding model
```

Coverage includes ingestion, graph extraction, chunks and spans, role/client
isolation, hybrid retrieval, rebuilds, SQLite read-only snapshots, auth order,
safe provider failures, DeepSeek request/response validation, citation scoping,
and seeded demo startup. Synthesis unit/API tests stub the network; the model is
only contacted in an explicit live run with `AIAND_API_KEY` set.

## Implementation boundaries

- `kb/` owns document parsing, chunking, embeddings, the property graph, and
  hybrid search. Each `GraphStore` wraps one client file; API reads use SQLite
  `mode=ro` and one read snapshot.
- `src/sakura_guardian/knowledge.py` composes verified client scope, retrieval,
  and answer orchestration. It never accepts a client selector.
- `src/sakura_guardian/synthesis.py` is the narrow ai& adapter. Retrieved text
  is treated as untrusted data, responses are Pydantic-validated strict JSON,
  and only server-provided chunk IDs can become citations.
- `src/sakura_guardian/demo.py` owns idempotent packaged seeds and isolated demo
  construction. Existing JSON-brief symlink protections are unchanged.
- `src/sakura_guardian/static/` is the same-process product UI. Model and
  document content is inserted with `textContent`; requests are abortable and
  sequence-checked so stale role/workspace responses cannot replace newer ones.
