# 「探す時間ゼロ」AI — Build Brief

**Team:** Tomorrow Net ｜ **Build window:** 10:30–16:10 ｜ **Demo:** 2 min + 2 min Q&A

## Goal
A user asks a question in plain Japanese or English. The AI searches the internal docs (mail, minutes, proposals, specs, chat) and returns **answer + sources + next actions** in under 1 minute, instead of a 10–20 minute manual search.

## Scope
- **In:** one fictional project, ~20 docs in Japanese, answers in the language of the question, cloud LLM via the **ai& API**.
- **Out:** real data, real connectors (Outlook/Slack/file servers), PDF parsing, local model hosting.

## v0: done by ~11:30
```
corpus/*.md ──► loader ──► [role filter] ──► prompt (all docs + question) ──► ai& API ──► JSON ──► Streamlit UI
```
- **Corpus:** `corpus/{mail,minutes,proposals,specs,chat}/*.md`. Each file starts with a front-matter header: `id, source, date, author, author_role, project, access`.
- **No retrieval in v0.** About 20 short docs fit in one prompt.
- **LLM:** ai& API through an OpenAI-compatible client, with `base_url` and model set in `.env`.
- **Output schema (JSON):**
  `answer`, `sources[{doc_id, quote}]`, `related_docs[]`, `decisions[]`, `cautions[]`, `conflicts[]`, `next_actions[]`, `ask_who{name, role, reason}`
- **UI:** a question box, an answer card, source chips that open the doc with the quote highlighted, and the elapsed time shown on screen.

## Stretch layers: 11:30–14:30, one owner each
1. **Agentic search trail.** Replace "all docs in the prompt" with tool calls: `search(query, source?)` (keyword/BM25 over the corpus) and `open_doc(id)`. The UI shows each step: 「メールを検索 → 議事録 11/18 を開く → …」
2. **Conflict detection.** The AI compares doc dates and reports when a later doc overrides an earlier decision, e.g. 「11/10 議事録では納期 2/15 → 11/18 メールで 3/1 に変更」.
3. **Who-to-ask.** If the answer isn't in the docs, say so and suggest a person based on the authors and roles in the metadata.
4. **Permissions.** A role selector (営業 / 技術 / 管理職) filters docs by their `access` field before anything reaches the LLM. Restricted info is never shown, and the AI says to ask a manager instead.

## Corpus plan: fictional deal 「架空商事 GPUサーバ導入案件」
~20 docs: 6 emails, 4 sets of minutes, 2 proposal drafts, 3 specs, 4 chat exports, 1 progress memo. **Plant these:**
- A delivery date decided in the minutes, then changed in a later email (**conflict**)
- A power/rack requirement buried in a spec (**plain retrieval**)
- Open items and action owners spread across the minutes and chat (**decisions/next actions**)
- A discount rate found only in a doc with `access: manager` (**permissions**)
- Maintenance contract terms not covered in any doc (**who-to-ask**)

## Demo script: 5 questions, each mapped to a planted fact
1. 「架空商事案件の納期は？」 → answer + conflict flag
2. 「顧客の電源要件は？」 → spec quote with source
3. 「前回の会議の決定事項と次のアクションは？」 → decisions + next actions
4. 「保守契約の条件は誰に聞けばいい？」 → not in the docs, suggests a person
5. Switch the role to 技術 and ask 「値引き率は？」 → blocked by permissions

## Team split
| Who | Owns |
|---|---|
| A | Fake corpus + planted facts + the 5 demo questions with expected answers |
| B | ai& API client, prompt, JSON schema, conflict and who-to-ask logic |
| C | Streamlit UI, source viewer, timer, role selector, search-trail display |
| D | Agentic loop: `search` / `open_doc` tools, BM25 |
| E | Integration, test runs against the 5 questions, pitch + demo script |

## Timeline
- **10:30–11:30** v0 working end to end (the corpus can start with 5 docs)
- **11:30–14:30** stretch layers in parallel, merged into main every hour
- **14:30–15:30** feature freeze, fix failures on the 5 demo questions
- **15:30–16:10** rehearse the 2-minute demo twice and record a backup video

## To confirm with ai& at 10:00
- Endpoint, auth, model names, and rate limits for 5 people
- Does it support tool/function calling and JSON mode? (If not: use a prompt-based ReAct loop for layer 1 and parse JSON from text.)
- What hardware serves the API? (We'd mention AMD in the pitch only if it's confirmed.)
