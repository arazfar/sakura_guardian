# sakura_guardian

## 90-second offline demo

After the locked dependencies are installed, launch everything with one command:

```sh
uv run --frozen sakura-guardian demo run
```

Open the printed loopback URL. No browser token setup, internet access, frontend
build, or external assets are needed. Each launch generates fresh credentials
and rebuilds both real mock graphs in a private temporary directory, ignoring
`SAKURA_DATA_DIR` and `--data-dir`. The header always identifies **Mock data**
and the active workspace.

| Time | Presenter path |
| --- | --- |
| 0–15 sec | Launch and open the URL. **Acme → Atlas** is already on stage: **Mira Chen owns Atlas**, supported by `atlas.json`. |
| 15–30 sec | Tab to `atlas.json` and press Enter. The **Imported fact** shows project `p-17`, owner `u-1`, the stored `OWNED_BY` direction, and the filename. |
| 30–45 sec | Follow **Mira Chen**. Her incoming relationships show that she owns both **Atlas** and **Acme Beacon**. Open Acme Beacon and point out `acme-beacon.json`: one person connects two documents. |
| 45–60 sec | Click **Present Harbor**. The same `p-17`/`atlas.json` now says **Noah Reed owns Atlas**. Follow Noah to verify the incoming relationship and matching filename. |
| 60–75 sec | Search Harbor for **Acme Beacon**: **0 results**. Nothing from Acme leaks into Harbor's results, owner, evidence, history, or workspace label. |
| 75–90 sec | Click **Present Acme** to return to Mira's Atlas. Stop with Ctrl+C; the temporary root is removed. Run the same command again for a completely fresh start. |

If the default port is occupied, the command reports it without printing a URL;
stop that process or use `uv run --frozen sakura-guardian demo run --port 8765`.
For a one-time dependency install, use `uv sync --frozen --group dev` first.

A local hackathon prototype that builds one independent SQLite knowledge graph
per client. FastAPI search and neighborhood reads are scoped only by a verified
bearer token. A small, responsive knowledge explorer is served by the same local
process. There is no chat, embedding, LLM, watcher, or deployment component.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, from
the repository root, install exactly the locked environment (Python 3.10 or
newer; `uv` can provision Python):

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

Uvicorn binds only to `127.0.0.1:8000`.

### Use the knowledge explorer

Open **http://127.0.0.1:8000** in a browser. No Node installation, frontend
build, external fonts, or additional web server is needed. Get an operator demo
token with one of these commands and paste it into the access form:

```sh
uv run --frozen sakura-guardian credentials show acme
uv run --frozen sakura-guardian credentials show harbor
```

Search for `Atlas`, select the project, and follow `OWNED_BY` to see the owner and
`atlas.json`. Following Mira Chen also reveals Acme's second project and its
source. The interface keeps the token only in the current browser tab's session
storage; **Lock workspace** clears it locally. Search URLs never contain the
token, and the UI has no client selector. The equivalent curl flow remains
below.

In another terminal with the same `SAKURA_DATA_DIR`, these commands load the
generated tokens into shell variables without printing them:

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
and proof that an Acme rebuild leaves Harbor's database bytes unchanged. UI
routes are verified separately, including public static assets, restrictive
security headers, token checks that never open a graph database, isolated demo
credential selection, temporary-root cleanup, repeat launch, occupied ports, and
the complete absence of presenter routes in normal serve mode.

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
- `src/sakura_guardian/api.py` and `cli.py` are the user and operator entry
  points respectively. Only the CLI exposes graph rebuilds and client selection;
  the API accepts no client selector and opens only the verified client's
  existing database.
