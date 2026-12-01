# 「探す時間ゼロ」AI — Build Brief

**Team:** Tomorrow Net ｜ **Build window:** 10:30–16:10 ｜ **Demo:** 2 min + 2 min Q&A

## Goal
A user asks a question in plain Japanese or English. The AI searches a knowledge base built from internal docs (emails, documents, chats, minutes) and returns **answer + sources + next actions** in under 1 minute, instead of a 10–20 minute manual search.

## Target architecture
```
Emails ─┐
Docs   ─┼─► Searchable knowledge base ─► Retrieval engine ─► ai& Inference API ─► Answer + Sources + Next Actions
Chats  ─┤   (chunks, embeddings,          (find the most       (answer grounded in
Minutes─┘    source metadata)              relevant chunks)     retrieved chunks only)
```

## Scope
- **In:** one fictional project, ~50–80 docs in Japanese (enough that retrieval is clearly needed), answers in the language of the question, cloud LLM via the **ai& API**, a lightweight embedding model (ai& endpoint if available, otherwise a small local CPU model).
- **Out:** real data, real connectors (Outlook/Slack/file servers), PDF parsing, local LLM hosting, vector DB servers.

## v0: done by ~11:30
```
corpus/*.md ──► ingest (chunk + metadata) ──► knowledge base (BM25 index)
question ──► [role filter] ──► BM25 top-k ──► prompt (chunks + question) ──► ai& API ──► JSON ──► Streamlit UI
```
- **Corpus:** `corpus/{emails,documents,chats,minutes}/*.md`. `documents/` holds proposals, specs and memos. Each file starts with a front-matter header: `id, source, doc_type, date, author, author_role, project, access`.
- **Ingestion:** split each doc into chunks of ~300–500 characters, on paragraph boundaries where possible. Each chunk carries its doc's front-matter plus `chunk_id`. Store as JSONL; build the index in memory at startup.
- **Retrieval (v0):** BM25 over character bigrams (no Japanese tokenizer needed). Apply the `access` filter **before** ranking so restricted chunks never reach the LLM. Top-k ≈ 8, then sort the selected chunks by date before prompting.
- **Fallback flag:** `RETRIEVAL=off` puts all docs into the prompt, in case retrieval breaks right before the demo.
- **LLM:** ai& API through an OpenAI-compatible client, with `base_url` and model set in `.env`. The prompt says: answer only from the provided chunks, and say "not found" otherwise.
- **Output schema (JSON):**
  `answer`, `sources[{doc_id, chunk_id, quote}]`, `related_docs[]`, `decisions[]`, `cautions[]`, `conflicts[]`, `next_actions[]`, `ask_who{name, role, reason}`, `found` (bool)
- **UI:** a question box, an answer card, source chips that open the doc with the quote highlighted, a retrieval-trail panel (the retrieved chunks with source type, date and score), and the elapsed time shown on screen.

## Layer 1 (core, by ~12:30): embeddings + hybrid retrieval
- Embed every chunk at ingest time; store vectors as `.npy` next to the JSONL. Cosine similarity in numpy; no vector DB.
- Hybrid ranking: combine BM25 and embedding scores with reciprocal rank fusion.
- Embedding model: the ai& embeddings endpoint if it exists, otherwise `multilingual-e5-small` locally on CPU.

## Stretch layers: 12:30–14:30, one owner each
1. **Conflict detection.** The AI compares chunk dates and reports when a later doc overrides an earlier decision, e.g. 「11/10 議事録では納期 2/15 → 11/18 メールで 3/1 に変更」. This depends on retrieval: both chunks must land in the top-k, so it gets a dedicated retrieval test.
2. **Who-to-ask.** If the top retrieval score is below a threshold or the LLM returns `found: false`, say so and suggest a person. The people list (name, role, topics) is built from **all** doc metadata at ingest time, not only from the retrieved chunks.
3. **Permissions.** A role selector (営業 / 技術 / 管理職) sets a metadata filter on retrieval. Restricted info is never retrieved or shown, and the AI says to ask a manager instead.
4. **Live ingestion (optional demo moment).** Drop a new doc into `corpus/`, click "re-index", and a previously unanswerable question becomes answerable.
5. **Agentic search (only if time).** Let the LLM call `search(query, source?)` / `open_doc(id)` repeatedly instead of doing a single retrieval pass; the trail panel shows each step.

## Corpus plan: fictional deal 「架空商事 GPUサーバ導入案件」
~50–80 docs across the 4 source types. ~20 are "signal" docs: 6 emails, 4 sets of minutes, 2 proposal drafts, 3 specs, 4 chat exports, 1 progress memo. The rest are realistic filler (other projects, routine chatter, unrelated specs) so retrieval has something to filter out. **Plant these:**
- A delivery date decided in the minutes, then changed in a later email (**conflict**)
- A power/rack requirement buried in the middle of a long spec (**plain retrieval**)
- Open items and action owners spread across the minutes and chat (**decisions/next actions**)
- A discount rate found only in a doc with `access: manager` (**permissions**)
- Maintenance contract terms not covered in any doc (**who-to-ask**)

## Demo script: 5 questions, each mapped to a planted fact
1. 「架空商事案件の納期は？」 → answer + conflict flag
2. 「顧客の電源要件は？」 → spec quote with source; trail shows "searched N chunks, used 8"
3. 「前回の会議の決定事項と次のアクションは？」 → decisions + next actions
4. 「保守契約の条件は誰に聞けばいい？」 → not in the docs, suggests a person
5. Switch the role to 技術 and ask 「値引き率は？」 → blocked by permissions

## Team split
| Who | Owns |
|---|---|
| A | Corpus (signal + filler docs) + planted facts + the 5 demo questions with expected answers **and expected source chunks** |
| B | ai& API client, prompt, JSON schema, conflict and who-to-ask logic |
| C | Streamlit UI, source viewer, timer, role selector, retrieval-trail panel |
| D | Ingestion, chunking, knowledge base, BM25 + embeddings + hybrid ranking, access filter (**v0 critical path**) |
| E | Integration, retrieval checks (right chunks in the top-k for each question), end-to-end runs against the 5 questions, pitch + demo script |

## Timeline
- **10:30–11:30** v0 working end to end with BM25 retrieval (the corpus can start with 5 signal docs + a few filler)
- **11:30–12:30** embeddings + hybrid retrieval; corpus grows to full size
- **12:30–14:30** stretch layers in parallel, merged into main every hour
- **14:30–15:30** feature freeze, fix failures on the 5 demo questions (retrieval first, then prompt)
- **15:30–16:10** rehearse the 2-minute demo twice and record a backup video

## To confirm with ai& at 10:00
- Endpoint, auth, model names, and rate limits for 5 people
- Is there an **embeddings endpoint**? Which model, and does it handle Japanese well? (If not: local `multilingual-e5-small` on CPU.)
- Does it support tool/function calling and JSON mode? (If not: parse JSON from text; agentic layer uses a prompt-based ReAct loop.)
- Context window size, to pick the chunk size and top-k
- What hardware serves the API? (We'd mention AMD in the pitch only if it's confirmed.)
