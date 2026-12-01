# sakura_guardian

One knowledge base per client. A person asks a question in Japanese or English
and gets the passages that answer it from **their own client's** documents, each
with its source. They can also look up a project, follow a relationship, and see
which file supports it. With the ai& API configured, a model writes the answer
from those passages, too.

Which client is decided by the bearer token and by nothing else. Another
client's data never enters a build or a response.

```
 build, one client at a time                              read, client = the verified token

 sources/acme/*.json       ─►  databases/acme.sqlite3    ─►  GET /search   GET /nodes/{id}/neighbors
 documents/acme/**/*.md    ─►  knowledge/acme.sqlite     ─►  GET /knowledge/search

 sources/harbor/*.json     ─►  databases/harbor.sqlite3  ─►  the same routes, with Harbor's token
 documents/harbor/**/*.md  ─►  knowledge/harbor.sqlite
```

A knowledge base is built in four steps (`kb/`): read each Markdown document,
split it into passages, turn each passage into a vector and into keyword terms,
store both in one SQLite file. A question is answered by searching the vectors
(meaning) and the keywords (exact words) and merging the two rankings.

A document is a Markdown file that starts with a front-matter block giving its
`id`, `source` (`email`, `document`, `chat` or `minutes`), `date` and `project`.

## Demo in one minute

```sh
uv sync
uv run sakura-guardian demo start
```

Open <http://127.0.0.1:8000/>. The command creates two clients, Acme and Harbor,
builds both, and prints one token for each. The first run downloads the
embedding model (about 165 MB).

1. Paste **Acme's** token into トークン. The banner now says only acme's
   knowledge is loaded.
2. Click a question, for example 顧客の電源要件は？. The passages appear with
   their source: kind, document title, date. With the ai& API configured
   (see Options), the answer the model wrote from them appears above, with its
   注意点. Questions and answers pile up like a chat; switching
   to another client's token starts the conversation over.
3. In グラフ, search `Atlas` and click it: `—OWNED_BY→ Mira Chen`, 出典: `atlas.json`.
4. Paste **Harbor's** token over Acme's. The same question and the same lookup
   are asked again: the owner is now Noah Reed, and the passages come from
   Harbor's documents.

Both clients have a project `Atlas` with the ID `p-17` in a file called
`atlas.json`, and both have documents that mention 納期. Only the token differs.

## The same with curl

While the demo is running, in another terminal:

```sh
ACME_TOKEN="$(uv run sakura-guardian credentials show acme)"
HARBOR_TOKEN="$(uv run sakura-guardian credentials show harbor)"
curl -s -H "Authorization: Bearer ${ACME_TOKEN}" 'http://127.0.0.1:8000/nodes/p-17/neighbors'
curl -s -H "Authorization: Bearer ${HARBOR_TOKEN}" 'http://127.0.0.1:8000/nodes/p-17/neighbors'
```

```json
{"node":{"id":"p-17","type":"Project","name":"Atlas"},"neighbors":[{"direction":"outgoing","relationship":"OWNED_BY","node":{"id":"u-1","type":"Person","name":"Mira Chen"},"sources":["atlas.json"]}]}
{"node":{"id":"p-17","type":"Project","name":"Atlas"},"neighbors":[{"direction":"outgoing","relationship":"OWNED_BY","node":{"id":"u-1","type":"Person","name":"Noah Reed"},"sources":["atlas.json"]}]}
```

The same question to each client's documents:

```sh
curl -s --get -H "Authorization: Bearer ${ACME_TOKEN}" --data-urlencode 'q=納期は？' 'http://127.0.0.1:8000/knowledge/search'
curl -s --get -H "Authorization: Bearer ${HARBOR_TOKEN}" --data-urlencode 'q=納期は？' 'http://127.0.0.1:8000/knowledge/search'
```

Acme's first passage says 納期は2027年2月15日, Harbor's says 納期は2027年6月30日.

With the ai& API configured (below), the same question gets a written answer:

```sh
curl -s -H "Authorization: Bearer ${ACME_TOKEN}" -H "Content-Type: application/json" \
  -d '{"question": "納期は？"}' http://127.0.0.1:8000/knowledge/answer'
```

```json
{"answer": "納期は2027年2月15日です。", "cautions": ["…"], "citations": [{"doc_id": "MIN-20261110-01", "title": "…", "source": "minutes", "date": "2026-11-10", "text": "納期は2027年2月15日…"}]}
```

The model is given only the question and that client's five best passages. What
it writes back is one JSON object — the answer, its cautions, and the numbers
of the passages it used; the citations shown are
always the stored passages themselves.

| Route | Returns |
|---|---|
| `GET /me` | the client the token belongs to, and whether answers are written |
| `GET /search?q=` | projects and people whose name or ID contains `q` (at most 25) |
| `GET /nodes/{id}/neighbors` | the node, its relationships, and the files that support each |
| `GET /knowledge/search?q=&k=` | the `k` best passages (default 5, at most 25): `doc_id`, `title`, `source`, `date`, `text` |
| `POST /knowledge/answer` | `{"question": "…"}` → the answer, its 注意点, and the passages it cited |
| `POST /knowledge/answer/stream` | the same, as server-sent events: the answer's text while it is written, the citations at the end |

The page uses the stream: the answer appears as the model writes it. The plain
route waits and returns the whole answer at once, as curl does above.

Every route needs `Authorization: Bearer <token>`; without a valid one the
answer is 401. A `client=` parameter, a header or a path in the request changes
nothing.

## Where things are

- `src/sakura_guardian/` is the client boundary: `credentials.py` (token →
  client), `config.py` (the two clients and their folders), `source.py`,
  `extraction.py`, `store.py` and `importer.py` (briefs → project graph),
  `knowledge.py` (the document search and the answer routes),
  `synthesizer.py` (the ai& client, the prompt, the reply it accepts),
  `demo.py` and `demo_documents/` (sample data), `cli.py`, `api.py`, and the
  page in `knowledge_ui/`.
- `kb/` knows nothing about clients: `metadata.py` reads a document,
  `chunker.py` splits it, `embedder.py` makes vectors, `store.py` is the SQLite
  file, `retrieve.py` searches it, `ingest.py` runs the four steps for one folder.
- **When the real file server exists, replace `source.py`.** It is the local
  stand-in: given one client's folder it yields `(filename, bytes)`, never
  discovers clients, and never looks at the parent folder. Documents are still
  read straight from `documents/<client>/`; a connector has to deliver them
  there, and `source.py` only checks that folder for symlinks.

## Options

- `uv run sakura-guardian demo start --port 8020` serves on another port, and
  `SAKURA_DATA_DIR=/some/folder` keeps the data somewhere other than
  `~/.local/share/sakura-guardian`.
- **Written answers** need the ai& API, reached through an OpenAI-compatible
  client. Set `AIAND_API_KEY` — as an environment variable, or with the same
  key in a `.env` file in the folder you run the command from (a real variable
  always wins over the file, and its keys are read without case). The key is
  the only required setting: the endpoint defaults to
  `https://api.aiand.com/v1`, the model to DeepSeek Flash
  (`deepseek-ai/deepseek-v4.1-flash-1017`); override them with
  `AIAND_BASE_URL` and `AIAND_MODEL`. `AIAND_TIMEOUT` (seconds, default 60)
  is optional too. Without a key the feature stays off, `GET /me` says so, and
  the page keeps showing the passages alone; the settings are re-read on every
  request, so no restart is needed to turn it on or off. Be aware of what this
  sends out: the five passages of the asking client's documents, and the
  question.
- **Answers take seconds, not tens of seconds.** The model's own default is to
  reason at "high" effort before writing; this project asks for `none`
  (`AIAND_REASONING`) because the answer only has to rest on five short
  passages. Set `low` or `high` for harder questions, or `off` to send no
  reasoning setting at all.
- After using this branch, the full version needs its knowledge base ingested
  again: both keep it in `knowledge/<client>.sqlite`, in different formats.
- `EMBED_BACKEND=hash` works without the model (keyword-like matching only). Set
  it for the build and for the server alike.
- The steps of `demo start` on their own: `credentials create`, `demo seed`,
  `build acme`, `build harbor`, `serve`.
- `uv run pytest` runs the tests; add `-m "not model"` to skip those that load
  the embedding model.

## Deliberately not here

- **The answer is only as good as the passages.** The model must ground its
  answer in the five retrieved passages and say when they do not contain it;
  there is no checker beyond that, and no conversation: one question, one
  answer.
- **Access is per client only.** Whoever holds a client's token can read all of
  that client's documents. There are no users and no per-document permissions.
- No real file server, no watching for new files, no deployment. The server
  listens on `127.0.0.1` only, and the tokens are local demo secrets.
