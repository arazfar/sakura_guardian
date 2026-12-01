"""Check one client's graph: are the stored chunks and vectors what ingest should have written?

    uv run python -m kb.check --client 架空商事                         # chunks, vectors, keyword rows
    uv run python -m kb.check --client 架空商事 --golden golden.json     # + where the expected chunks rank
    uv run python -m kb.check --client 架空商事 --show MIN-20261110-01   # one document's chunks, as encoded

Run it after every ingest. It exits 1 and lists what is wrong when:

  chunks   a chunk's text is not ``body[char_start:char_end]`` of its document,
           chunks overlap, document text is in no chunk, or the stored chunks
           are not what the chunker produces now (the graph is stale)
  vectors  a chunk has no vector, a vector has the wrong size or is not a
           finite unit vector, or it is not the encoding of its chunk
  keyword  a chunk has no keyword-index row, or the row is not the
           tokenisation of its chunk
  golden   a chunk a question needs is in the top-k of neither vector nor
           keyword search, or a role can reach a document it must not see

``--golden`` takes a JSON list, one entry per question. Every ``expect`` pair
is required (a conflict question needs both of its chunks retrieved)::

    [{"q": "架空商事案件の納期は？",
      "expect": [["MIN-20261110-01", "納期は2027年2月15日"], ["EML-20261118-01", "2027年3月1日"]]},
     {"q": "値引き率は？", "role": "技術", "absent": ["MEM-20261120-01"]}]

``role`` defaults to 管理職. An ``expect`` pair is a document id and a substring
of the chunk that answers the question. See tests/fixtures/golden.json.

The ranks are per search: rank fusion belongs to the retrieval engine, so
"in the top-k of one search" means the chunk is reachable, not that the fused
top-k contains it.

An operator tool, like ingest: it reads the whole file, whatever the access
level (only the golden questions search as a role). It never writes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sqlite3
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kb.access import normalize_role
from kb.chunker import chunk_document
from kb.embedder import Embedder, get_embedder
from kb.ingest import DEFAULT_DATA
from kb.models import Chunk, Document
from kb.store import GraphStore, chunk_node_id, doc_node_id, search_terms

TOP_K = 8  # how many chunks the retrieval engine hands the LLM (brief.md, "Retrieval")
DEFAULT_ROLE = "管理職"  # reads every access level in the policy

# How far a stored vector may be from unit length, and its cosine from a fresh
# encoding of the same text, before it is reported. The model itself is
# reproducible to about 1e-6.
_TOLERANCE = 1e-3

_DOC_FIELDS = tuple(f.name for f in dataclasses.fields(Document) if f.name not in ("body", "extra"))


@dataclasses.dataclass(frozen=True)
class _Stored:
    """What one client's graph file holds, unfiltered. Keys are node ids."""

    meta: dict[str, str]
    docs: dict[str, Document]  # rebuilt from the Document nodes and their bodies
    chunks: dict[str, dict[str, Any]]  # Chunk node props
    vectors: dict[str, bytes]
    terms: dict[str, str]


def _load(data_dir: str | Path, client: str) -> _Stored:
    with GraphStore.open_client(data_dir, client) as store:  # rejects a bad name or another client's file
        meta, path = store.meta(), store.path
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        nodes = conn.execute("SELECT id, label, props FROM nodes WHERE label IN ('Document', 'Chunk')").fetchall()
        bodies = dict(conn.execute("SELECT doc_id, body FROM doc_bodies"))
        vectors = dict(conn.execute("SELECT node_id, vec FROM embeddings"))
        terms = dict(conn.execute("SELECT node_id, terms FROM chunk_terms"))
    finally:
        conn.close()
    docs, chunks = {}, {}
    for node_id, label, raw in nodes:
        props = json.loads(raw)
        if label == "Chunk":
            chunks[node_id] = props
        else:
            core = {name: props[name] for name in _DOC_FIELDS}
            extra = {key: value for key, value in props.items() if key not in core}
            docs[node_id] = Document(**core, body=bodies.get(props["id"], ""), extra=extra)
    return _Stored(meta, docs, chunks, vectors, terms)


# --------------------------------------------------------------------------- stored graph


def check_graph(data_dir: str | Path, client: str, embedder: Embedder) -> list[str]:
    """Every problem found in the client's stored chunks, vectors and keyword rows.

    Empty when the graph is sound. ``embedder`` must be the one the graph was
    built with for the vectors to be compared against a fresh encoding.
    """
    stored = _load(data_dir, client)
    fresh = {chunk_node_id(c.chunk_id): c for doc in stored.docs.values() for c in chunk_document(doc)}
    return _chunk_problems(stored, fresh) + _index_problems(stored, fresh, embedder)


def _same_span(props: dict[str, Any], chunk: Chunk) -> bool:
    return (props["char_start"], props["char_end"], props["text"]) == (chunk.char_start, chunk.char_end, chunk.text)


def _chunk_problems(stored: _Stored, fresh: dict[str, Chunk]) -> list[str]:
    problems: list[str] = []
    by_doc: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for node_id, props in stored.chunks.items():
        by_doc[doc_node_id(props["doc_id"])].append((node_id, props))

    for doc_node in sorted(by_doc.keys() - stored.docs.keys()):
        problems.append(f"{doc_node}: {len(by_doc[doc_node])} chunk(s) of a document that is not in the graph")
    for doc_node, doc in sorted(stored.docs.items()):
        body = doc.body
        covered = bytearray(len(body))
        previous: tuple[str, int] | None = None  # (node id, char_end) of the chunk before this one
        for node_id, props in sorted(by_doc[doc_node], key=lambda item: item[1]["char_start"]):
            start, end = props["char_start"], props["char_end"]
            if body[start:end] != props["text"]:
                problems.append(f"{node_id}: text is not body[{start}:{end}] of its document")
            if previous is not None and start < previous[1]:
                problems.append(f"{node_id}: overlaps {previous[0]}")
            low, high = max(start, 0), min(end, len(body))
            covered[low:high] = b"\x01" * max(high - low, 0)
            previous = (node_id, end)
        dropped = sum(1 for char, hit in zip(body, covered) if not hit and not char.isspace())
        if dropped:
            problems.append(f"{doc_node}: {dropped} non-space character(s) are in no chunk")

    stale = sorted(
        node_id
        for node_id in stored.chunks.keys() | fresh.keys()
        if node_id not in stored.chunks
        or node_id not in fresh
        or not _same_span(stored.chunks[node_id], fresh[node_id])
    )
    if stale:
        problems.append(
            f"{len(stale)} chunk(s) differ from what the chunker produces now, "
            f"e.g. {', '.join(stale[:3])} (re-run ingest)"
        )
    return problems


def _index_problems(stored: _Stored, fresh: dict[str, Chunk], embedder: Embedder) -> list[str]:
    problems: list[str] = []
    for node_id in sorted(stored.chunks.keys() - stored.vectors.keys()):
        problems.append(f"{node_id}: chunk has no vector")
    for node_id in sorted(stored.vectors.keys() - stored.chunks.keys()):
        problems.append(f"{node_id}: vector for a node that is not a chunk")
    for node_id in sorted(stored.chunks.keys() - stored.terms.keys()):
        problems.append(f"{node_id}: chunk has no keyword-index row")
    for node_id in sorted(stored.terms.keys() - stored.chunks.keys()):
        problems.append(f"{node_id}: keyword-index row for a node that is not a chunk")

    # The encoded text is not stored, so only a chunk the chunker still
    # produces has a known text to compare its vector and terms against.
    current = {
        node_id: chunk
        for node_id, chunk in fresh.items()
        if node_id in stored.chunks and _same_span(stored.chunks[node_id], chunk)
    }

    dim = int(stored.meta["dim"])
    sound: dict[str, np.ndarray] = {}
    for node_id in sorted(stored.chunks.keys() & stored.vectors.keys()):
        blob = stored.vectors[node_id]
        if len(blob) != dim * 4:
            problems.append(f"{node_id}: vector has {len(blob)} bytes, expected {dim * 4} (dim {dim})")
            continue
        vector = np.frombuffer(blob, dtype="<f4")
        norm = float(np.linalg.norm(vector))
        if not (np.isfinite(vector).all() and abs(norm - 1.0) <= _TOLERANCE):
            problems.append(f"{node_id}: vector is not a finite unit vector (norm {norm:.4f})")
            continue
        sound[node_id] = vector

    built_with = stored.meta["embedder"]
    if embedder.name != built_with:
        problems.append(
            f"indexed with {built_with!r} but the current embedder is {embedder.name!r}: "
            "vectors were not compared to a fresh encoding, and vector search will refuse this embedder"
        )
    else:
        comparable = [node_id for node_id in sound if node_id in current]
        encoded = embedder.embed_passages([current[node_id].embed_text for node_id in comparable])
        for node_id, vector in zip(comparable, encoded):
            cosine = float(sound[node_id] @ vector)
            if cosine < 1.0 - _TOLERANCE:
                problems.append(
                    f"{node_id}: stored vector differs from a fresh encoding of the chunk (cosine {cosine:.4f})"
                )

    for node_id in sorted(stored.terms.keys() & current.keys()):
        if stored.terms[node_id] != " ".join(search_terms(current[node_id].embed_text)):
            problems.append(f"{node_id}: keyword terms differ from a fresh tokenisation of the chunk")
    return problems


# --------------------------------------------------------------------------- golden questions


def check_golden(
    data_dir: str | Path,
    client: str,
    embedder: Embedder,
    golden: Sequence[dict[str, Any]],
    *,
    top_k: int = TOP_K,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Where the chunks each question needs rank in vector and in keyword search.

    ``golden`` is the parsed ``--golden`` file (see the module docstring).

    Returns ``(rows, problems)``: one row per expectation with its 1-based
    ``vector_rank`` and ``keyword_rank`` (``None`` when the search does not
    return it at all). It is a problem when an expected chunk is in the top
    ``top_k`` of neither search, or when the role can reach an ``absent`` document.

    Raises ``ValueError`` if ``embedder`` is not the one the graph was built with.
    """
    stored = _load(data_dir, client)
    everything = max(len(stored.chunks), 1)
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    with GraphStore.open_client(data_dir, client) as store:
        for entry in golden:
            question, role = entry["q"], entry.get("role", DEFAULT_ROLE)
            if normalize_role(role) is None:
                problems.append(f"{question!r}: unknown role {role!r}")
                continue
            searches = {
                "vector_rank": [node_id for node_id, _ in store.vector_search(question, role, embedder, k=everything)],
                "keyword_rank": [node_id for node_id, _ in store.keyword_search(question, role, k=everything)],
            }
            expectations = [*entry.get("expect", ()), *((doc_id, None) for doc_id in entry.get("absent", ()))]
            for doc_id, needle in expectations:  # needle None: the whole document must be absent
                wanted = {
                    node_id
                    for node_id, props in stored.chunks.items()
                    if props["doc_id"] == doc_id and (needle is None or needle in props["text"])
                }
                ranks = {name: _best_rank(order, wanted) for name, order in searches.items()}
                row = {"q": question, "role": role, "doc_id": doc_id, "needle": needle, "absent": needle is None}
                rows.append({**row, **ranks})
                found = [rank for rank in ranks.values() if rank is not None]
                if needle is None:
                    if doc_node_id(doc_id) not in stored.docs:
                        problems.append(f"{question!r}: {doc_id} is not in the graph, so its absence proves nothing")
                    elif found or store.document(doc_id, role) is not None:
                        problems.append(f"{question!r} as {role}: {doc_id} must not be readable, but it is")
                elif not wanted:
                    problems.append(f"{question!r}: no chunk of {doc_id} contains {needle!r}")
                elif not found or min(found) > top_k:
                    problems.append(
                        f"{question!r} as {role}: {doc_id} {needle!r} is outside the top {top_k} "
                        f"(vector rank {ranks['vector_rank'] or '-'}, keyword rank {ranks['keyword_rank'] or '-'})"
                    )
    return rows, problems


def _best_rank(order: list[str], wanted: set[str]) -> int | None:
    return next((rank for rank, node_id in enumerate(order, 1) if node_id in wanted), None)


# --------------------------------------------------------------------------- show + command line


def show(data_dir: str | Path, client: str, doc_id: str) -> str:
    """One stored document's chunks, each as the text the embedding model is given.

    This is what the chunker produces from the stored document now;
    ``check_graph`` says whether the stored chunks are still the same.
    """
    doc = _load(data_dir, client).docs.get(doc_node_id(doc_id))
    if doc is None:
        raise ValueError(f"no document {doc_id!r} in client {client!r}")
    parts = [f"{doc.id}  {doc.title}  ({doc.source}, {doc.date}, access {doc.access}, {len(doc.body)} chars)"]
    for chunk in chunk_document(doc):
        parts.append(
            f"\n--- {chunk.chunk_id}  body[{chunk.char_start}:{chunk.char_end}]  "
            f"{len(chunk.embed_text)} chars encoded"
        )
        parts.append(chunk.embed_text)
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client", required=True, help="the client whose graph to check")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder holding the per-client graphs")
    parser.add_argument("--golden", type=Path, help="JSON file of questions and the chunks they must reach")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"how deep a golden chunk may rank (default {TOP_K})")
    parser.add_argument("--show", metavar="DOC_ID", help="print one document's chunks as they are encoded, and stop")
    args = parser.parse_args(argv)

    try:
        if args.show:
            print(show(args.data, args.client, args.show))
            return
        stored = _load(args.data, args.client)
        golden = json.loads(args.golden.read_text(encoding="utf-8")) if args.golden else []
    except (OSError, ValueError) as exc:  # no such graph or file, another client's graph, bad JSON
        parser.error(str(exc))

    meta = stored.meta
    print(
        f"{args.client}: {len(stored.docs)} docs, {len(stored.chunks)} chunks, "
        f"dim {meta['dim']}, {meta['embedder']}, built {meta['built_at']}"
    )
    sizes = [len(props["text"]) for props in stored.chunks.values()]
    if sizes:
        print(f"chunk chars: min {min(sizes)}, median {int(statistics.median(sizes))}, max {max(sizes)}")

    embedder = get_embedder()
    problems = check_graph(args.data, args.client, embedder)
    if golden:
        try:
            rows, golden_problems = check_golden(args.data, args.client, embedder, golden, top_k=args.top_k)
        except ValueError as exc:  # the graph was built with another embedder
            problems.append(f"golden questions not run: {exc}")
        else:
            print(f"golden questions (rank in each search; top {args.top_k} of either passes):")
            print("  vec    kw  role  question -> expected")
            for row in rows:
                expected = "must be absent" if row["absent"] else repr(row["needle"])
                print(
                    f"{row['vector_rank'] or '-':>5} {row['keyword_rank'] or '-':>5}  "
                    f"{row['role']}  {row['q']} -> {row['doc_id']} {expected}"
                )
            problems += golden_problems

    if problems:
        print(f"FAILED: {len(problems)} problem(s)")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
