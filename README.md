# sakura_guardian

A local hackathon prototype that builds one independent SQLite knowledge graph
per client. FastAPI search and neighborhood reads are scoped only by a verified
bearer token. There is no chat, LLM, watcher, or deployment component, and no
frontend beyond one static test page.

`kb/` adds a second, document-level knowledge base per client (chunks,
embeddings, keyword index) that the same API serves through
`GET /knowledge/search`; see [Knowledge base search](#knowledge-base-search).

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, from
the repository root, install exactly the locked environment (Python 3.11 to
3.13; `uv` can provision Python):

```sh
uv sync --frozen --group dev
```

All runtime data defaults to `~/.local/share/sakura-guardian`, outside the code
tree. To choose another operator-owned location, export this before every
command below:

```sh
export SAKURA_DATA_DIR="$HOME/.local/share/sakura-guardian"
```

The data root contains fixed source folders `sources/acme` and `sources/harbor`,
separate databases `databases/acme.sqlite3` and `databases/harbor.sqlite3`, and
a mode-0600 `credentials.json`. The generated tokens are local secrets: do not
commit them or put them in URLs, shell tracing, or application logs.

## Create and build the demo

Generate distinct random credentials without printing them, seed the two
isolated source folders, and rebuild each graph separately:

```sh
uv run --frozen sakura-guardian credentials create --quiet
uv run --frozen sakura-guardian demo seed
uv run --frozen sakura-guardian build acme
uv run --frozen sakura-guardian build harbor
```

`credentials create` prints both tokens when `--quiet` is omitted. It will not
replace existing tokens unless the operator explicitly supplies `--force`.
Seeding is repeatable when the demo files are unchanged, but refuses to
overwrite edited briefs or follow symlinks.

The demo deliberately gives both clients `atlas.json`, project ID `p-17`, and
project name `Atlas`, while assigning different owners. Acme also has
`acme-beacon.json`, owned by Mira Chen, demonstrating two documents connected
through one person. Harbor has its own unique `harbor-only.json` brief.

## Start the API

```sh
uv run --frozen sakura-guardian serve
```

Uvicorn binds only to `127.0.0.1:8000`. In another terminal with the same
`SAKURA_DATA_DIR`, these commands load the generated tokens into shell variables
without printing them:

```sh
ACME_TOKEN="$(uv run --frozen sakura-guardian credentials show acme)"
HARBOR_TOKEN="$(uv run --frozen sakura-guardian credentials show harbor)"
```

Reproduce both Atlas search responses with exactly the same request and only
the credential changed:

```sh
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${ACME_TOKEN}" \
  'http://127.0.0.1:8000/search?q=Atlas'
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${HARBOR_TOKEN}" \
  'http://127.0.0.1:8000/search?q=Atlas'
```

Both return project `p-17`, typed `Project`, named `Atlas`. Follow the identical
relationship request for each graph:

```sh
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${ACME_TOKEN}" \
  'http://127.0.0.1:8000/nodes/p-17/neighbors'
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${HARBOR_TOKEN}" \
  'http://127.0.0.1:8000/nodes/p-17/neighbors'
```

The first response contains an outgoing `OWNED_BY` relationship to **Mira Chen**,
supported by `atlas.json`. The second contains **Noah Reed**, also supported by
that graph's own `atlas.json`. Querying Acme for `/nodes/p-70/neighbors` returns
the same generic 404 as an ID that exists nowhere, rather than disclosing
Harbor's unique project.

The two read operations are:

- `GET /search?q=...`: case-insensitive substring matches on node names and
  source IDs. Results include `id`, `type`, and `name`, in stable order, capped
  at 25. `%`, `_`, and backslashes in the query are treated literally.
- `GET /nodes/{id}/neighbors`: the selected node plus immediate incoming and
  outgoing `OWNED_BY` relationships, neighboring typed nodes, directions, and
  sorted supporting relative filenames. The ID is looked up in the selected
  graph only. If two types use the same ID in one graph, the response is 409;
  an absent ID is 404.

Missing or malformed credentials and unknown tokens return 401. Client query
parameters, path hints, custom client headers, and folder/database names are
never used for authorization or graph selection.

## Knowledge base search

`kb/` builds a second graph per client from Japanese documents (emails,
documents, chats and minutes as Markdown with YAML front-matter; see
`brief.md`): chunks, embeddings and a keyword index. The API serves it under
the same token scope as the reads above.

Put one client's documents in a folder named after the client, build that
client's knowledge base into the data root, and check it. This example uses the
test fixtures as Acme's documents:

```sh
mkdir -p /tmp/sakura-documents
cp -R tests/fixtures/corpus /tmp/sakura-documents/acme
uv run --frozen python -m kb.ingest --root /tmp/sakura-documents --client acme \
  --data "$SAKURA_DATA_DIR/knowledge"
uv run --frozen python -m kb.check --client acme --data "$SAKURA_DATA_DIR/knowledge"
```

The first run downloads the embedding model (about 165 MB). To work offline,
set `EMBED_BACKEND=hash` for the build **and** for `serve`: it is a keyword-like
fallback, and a knowledge base is only searchable with the embedder it was
built with.

With the API running, ask a question as a role:

```sh
curl --fail --silent --show-error --get \
  -H "Authorization: Bearer ${ACME_TOKEN}" \
  --data-urlencode 'q=納期は？' --data-urlencode 'role=営業' \
  'http://127.0.0.1:8000/knowledge/search'
```

- `GET /knowledge/search?q=...&role=...&k=8`: the `k` chunks (default 8, at
  most 25) that best answer the question, from vector and keyword search fused
  by reciprocal rank. Each result carries the chunk text, its character span in
  the source document, the document's metadata, and its rank in each search.
- `role` is `営業`, `技術` or `管理職` (also `sales`, `tech`, `manager`). It is
  applied before ranking: a chunk of a document the role may not read is never
  returned. An unknown or missing role is 422.
- A client with no knowledge base, or one built with another embedding model,
  gets a generic 503.

The client still comes only from the token. The role does not: it is the
brief's demo role selector, a filter the caller chooses, not an authorization.

To try the search by hand, open <http://127.0.0.1:8000/knowledge/ui/> while the
API is running. Paste a client token (`sakura-guardian credentials show acme`),
pick a role, and ask. The page lists the passages in rank order with their
source, date, rank in each search, and the time the request took; changing the
role asks again. It is three static files that hold no data. The token is kept
only in the page and sent only as the `Authorization` header, document text is
written as text, never as HTML, and the page is served with a content security
policy that allows nothing but its own script, stylesheet and this server.

## Test

The pytest suite uses the real folder reader, importer, FastAPI routes,
`TestClient`/HTTPX, and temporary on-disk SQLite databases:

```sh
uv run --frozen pytest
```

Coverage includes both Atlas answers, unique-record and 404 isolation, invalid
credentials, ignored client hints, repeated facts and sources, idempotence,
edits and deletions, failed-build preservation, conflicting names, symlinked
files and folders, foreign keys and read-only connections, stable/capped search,
and proof that an Acme rebuild leaves Harbor's database bytes unchanged.

## Operator and connector boundaries

- `src/sakura_guardian/source.py` is the local stand-in to replace when the real
  file server is available. Its `read_local_folder(folder)` function accepts an
  **already-scoped** folder and yields `(relative filename, bytes)`. It never
  discovers clients or scans their common parent. A future connector should
  preserve this iterator contract, flat v1 behavior, and safe failure semantics;
  it should not invent a protocol here.
- `src/sakura_guardian/extraction.py` contains byte decoding, Pydantic brief
  validation, pure node/edge derivation, merging, and typed-name conflict checks.
- `src/sakura_guardian/store.py` contains all SQLite schema, write, and read
  operations. Rebuilds extract everything first, then delete/insert in one write
  transaction with foreign keys and uniqueness constraints. An extraction or
  source failure never opens a write transaction. Neighborhood reads use one
  read snapshot and SQLite `mode=ro`, with `query_only` enabled.
- `src/sakura_guardian/config.py` is operator-owned path resolution and the
  closed `acme`/`harbor` allowlist. `credentials.py` generates and verifies the
  token-to-client map on every request. `importer.py` rebuilds exactly one
  selected client.
- `src/sakura_guardian/knowledge.py` is the only place the API touches `kb/`.
  It opens `knowledge/<client>.sqlite` under the data root for the verified
  client, read-only, and refuses a file built for another client. Building that
  file is an operator step (`python -m kb.ingest`); unlike `source.py`, the
  `kb` reader walks the document folder recursively and does not yet reject
  symlinks.
- `src/sakura_guardian/api.py` and `cli.py` are the user and operator entry
  points respectively. Only the CLI exposes graph rebuilds and client selection;
  the API accepts no client selector and opens only the verified client's
  existing database.
