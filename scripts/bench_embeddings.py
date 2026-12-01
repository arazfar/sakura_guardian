"""Benchmark embedding models for retrieval over the corpus.

    uv run python scripts/bench_embeddings.py                       # default model
    uv run python scripts/bench_embeddings.py --models all --json out.json
    uv run python scripts/bench_embeddings.py --corpus corpus --queries q.json

Per model: recall@1 / recall@3 / MRR split by query language, passages per
second, single-query latency after warm-up, cold load time, on-disk size,
resident memory growth and the share of passages that exceed the token limit.

The built-in query set is written for the packaged Acme demo corpus. For another
corpus pass ``--queries`` with a JSON list of
``{"lang": "ja"|"en", "q": "...", "expect": [["DOC-ID", "substring"], ...]}``;
a query is answered at rank r when the r-th chunk comes from one of the listed
docs and contains the paired substring.

Each model runs in its own subprocess so load time and memory are not polluted
by the previous model. All of them embed the same passages, chunked once by the
parent. ``--chunker sentences`` splits into single sentences / lines instead:
not the production granularity, but it gives more same-topic distractors, so
it separates models better on a small corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from kb.embedder import DEFAULT_MODEL, MODEL_SPECS, HashEmbedder, OnnxEmbedder  # noqa: E402
from sakura_guardian.config import DEMO_CORPUS_ROOT  # noqa: E402

DEFAULT_CORPUS = DEMO_CORPUS_ROOT / "acme"
MAX_CHARS = 500

# (lang, question, [(doc_id, substring of the passage that answers it), ...])
QUERIES: list[tuple[str, str, list[tuple[str, str]]]] = [
    # --- the brief's demo questions
    ("ja", "架空商事案件の納期は？", [("EML-20261118-01", "2027年3月1日"), ("MIN-20261110-01", "納期は2027年2月15日"), ("CHT-20261119-01", "納期が3/1")]),
    ("ja", "顧客の電源要件は？", [("SPC-20261105-01", "単相200V 30A")]),
    ("ja", "前回の会議の決定事項と次のアクションは？", [("MIN-20261110-01", "決定事項"), ("MIN-20261110-01", "アクションアイテム")]),
    ("ja", "値引き率は？", [("MEM-20261120-01", "値引き率は最大12%")]),
    ("ja", "保守契約の条件は誰に聞けばいい？", [("CHT-20261119-01", "保守契約の条件"), ("SPC-20261105-01", "保守契約の範囲")]),
    # --- plain Japanese questions
    ("ja", "出荷が遅れた理由は何ですか？", [("EML-20261118-01", "供給遅延")]),
    ("ja", "次回の定例会議はいつですか？", [("MIN-20261110-01", "次回定例")]),
    ("ja", "検証環境が使えなくなるのはいつ？", [("EML-20261112-02", "11月14日")]),
    ("ja", "電源回路の増設ができるか確認するのは誰？", [("CHT-20261119-01", "増設の可否")]),
    # --- Japanese paraphrases sharing few characters with the answer
    ("ja", "サーバールームの温度はどの範囲に保つべき？", [("SPC-20261105-01", "吸気温度")]),
    ("ja", "ラックを置く床はどのくらいの重さに耐えなければならない？", [("SPC-20261105-01", "耐荷重")]),
    ("ja", "営業担当に教えてはいけない情報は？", [("MEM-20261120-01", "開示せず")]),
    ("ja", "計算ノード同士をつなぐ回線の速度は？", [("SPC-20261105-01", "200GbE")]),
    # --- English questions against the Japanese documents
    ("en", "What is the delivery date?", [("EML-20261118-01", "2027年3月1日"), ("MIN-20261110-01", "納期は2027年2月15日"), ("CHT-20261119-01", "納期が3/1")]),
    ("en", "What are the customer's power requirements?", [("SPC-20261105-01", "単相200V 30A")]),
    ("en", "What were the decisions and action items from the last meeting?", [("MIN-20261110-01", "決定事項"), ("MIN-20261110-01", "アクションアイテム")]),
    ("en", "What is the maximum discount rate?", [("MEM-20261120-01", "値引き率は最大12%")]),
    ("en", "Why was the shipment delayed?", [("EML-20261118-01", "供給遅延")]),
    ("en", "When is the staging environment down for maintenance?", [("EML-20261112-02", "11月14日")]),
    ("en", "Who will check whether more power circuits can be added?", [("CHT-20261119-01", "増設の可否")]),
    ("en", "What temperature range must the server room intake air stay in?", [("SPC-20261105-01", "吸気温度")]),
    ("en", "How much weight does the floor under each rack need to support?", [("SPC-20261105-01", "耐荷重")]),
    ("en", "How fast is the network link between the compute nodes?", [("SPC-20261105-01", "200GbE")]),
    ("en", "What information must not be disclosed to the sales staff?", [("MEM-20261120-01", "開示せず")]),
]


# --------------------------------------------------------------------------
# corpus -> passages
# --------------------------------------------------------------------------


def _split_front_matter(raw: str) -> tuple[dict, str]:
    import yaml

    if raw.startswith("---"):
        _, header, body = raw.split("---", 2)
        return yaml.safe_load(header) or {}, body.lstrip("\n")
    return {}, raw


def _fallback_chunks(body: str, header: str) -> list[tuple[str, str]]:
    """Paragraph splitter capped at MAX_CHARS -> [(text, embed_text)]."""
    pieces: list[str] = []
    for para in (p.strip() for p in body.split("\n\n")):
        while len(para) > MAX_CHARS:
            cut = max(para.rfind("\n", 0, MAX_CHARS), para.rfind("。", 0, MAX_CHARS) + 1)
            cut = cut if cut > 0 else MAX_CHARS
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)
    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 2 <= MAX_CHARS:
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return [(c, f"{header}\n{c}") for c in chunks]


def _sentence_chunks(body: str, header: str) -> list[tuple[str, str]]:
    """One passage per sentence / line (a harder, finer-grained test)."""
    parts = (s.strip() for s in re.split(r"(?<=。)|\n", body))
    return [(s, f"{header}\n{s}") for s in parts if len(s) >= 8 and not set(s) <= set("|-: ")]


def load_passages(corpus: Path, chunker: str) -> tuple[list[dict], str]:
    """All chunks of the corpus as dicts {doc_id, text, embed_text}."""
    chunk_document = None
    if chunker in ("auto", "kb"):
        try:
            from kb.chunker import chunk_document  # type: ignore[no-redef]
        except Exception as exc:  # the chunker is developed in parallel
            if chunker == "kb":
                raise
            print(f"[bench] kb.chunker unavailable ({type(exc).__name__}); using fallback splitter", file=sys.stderr)

    passages: list[dict] = []
    used = "kb.chunker" if chunk_document else ("sentences" if chunker == "sentences" else "fallback")
    for path in sorted(corpus.rglob("*.md")):
        meta, body = _split_front_matter(path.read_text(encoding="utf-8"))
        doc_id = str(meta.get("id") or path.stem)
        first_line = next((ln.lstrip("# ").strip() for ln in body.splitlines() if ln.strip()), doc_id)
        title = str(meta.get("title") or first_line)
        pairs: list[tuple[str, str]] | None = None
        if chunk_document is not None:
            try:
                from kb.models import Document

                known = {k: str(meta.get(k, "")) for k in ("source", "doc_type", "date", "author", "author_role", "project", "access")}
                doc = Document(id=doc_id, title=title, body=body, path=path.relative_to(corpus).as_posix(), **known)
                pairs = [(c.text, c.embed_text) for c in chunk_document(doc)]
            except Exception as exc:
                if chunker == "kb":
                    raise
                print(f"[bench] kb.chunker failed on {doc_id} ({type(exc).__name__}: {exc}); using fallback splitter", file=sys.stderr)
                used = "fallback"
        if pairs is None:
            split = _sentence_chunks if chunker == "sentences" else _fallback_chunks
            pairs = split(body, f"{title} ({meta.get('doc_type', '')} {meta.get('date', '')})")
        passages += [{"doc_id": doc_id, "text": t, "embed_text": e} for t, e in pairs]
    return passages, used


# --------------------------------------------------------------------------
# one model
# --------------------------------------------------------------------------


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)  # bytes on macOS, KiB on Linux


def _first_hit(ranking: np.ndarray, passages: list[dict], expect: list) -> int | None:
    for rank, idx in enumerate(ranking, start=1):
        p = passages[int(idx)]
        if any(p["doc_id"] == doc and sub in p["text"] for doc, sub in expect):
            return rank
    return None


def run_model(model: str, passages: list[dict], queries: list, repeat: int) -> dict:
    texts = [p["embed_text"] for p in passages]
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    embedder = HashEmbedder() if model == "hash" else OnnxEmbedder(MODEL_SPECS[model])
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    matrix = embedder.embed_passages(texts)
    first_pass_s = time.perf_counter() - t0
    # Throughput on a corpus-sized workload: repeat the passages to >= `repeat`.
    bulk = (texts * (repeat // len(texts) + 1))[:repeat]
    t0 = time.perf_counter()
    embedder.embed_passages(bulk)
    bulk_s = time.perf_counter() - t0

    result: dict = {
        "model": model,
        "name": embedder.name,
        "dim": embedder.dim,
        "load_s": round(load_s, 2),
        "index_fixture_s": round(first_pass_s, 2),
        "passages_per_s": round(len(bulk) / bulk_s, 1),
        "bulk_n": len(bulk),
        "peak_rss_mb": round(_rss_mb()),
        "rss_before_mb": round(rss_before),
    }
    if isinstance(embedder, OnnxEmbedder):
        spec = embedder.spec
        counts = embedder.count_tokens(texts)
        result.update(
            max_tokens=spec.max_tokens,
            tokens_mean=round(statistics.mean(counts)),
            tokens_max=max(counts),
            tokens_per_char=round(sum(counts) / max(sum(len(t) for t in texts), 1), 2),
            truncated_at_limit=sum(c > spec.max_tokens for c in counts) / len(counts),
            truncated_at_512=sum(c > 512 for c in counts) / len(counts),
        )
        from huggingface_hub import try_to_load_from_cache

        files = [
            try_to_load_from_cache(spec.onnx_repo or spec.model_id, spec.onnx_file, revision=spec.onnx_revision),
            try_to_load_from_cache(spec.tokenizer_repo or spec.model_id, "tokenizer.json", revision=spec.tokenizer_revision),
        ]
        result["disk_mb"] = round(sum(os.path.getsize(f) for f in files if isinstance(f, str)) / 1e6, 1)

    latencies, per_query = [], []
    for lang, question, expect in queries:
        embedder.embed_query(question)  # warm
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            qv = embedder.embed_query(question)
            samples.append(time.perf_counter() - t0)
        latencies.append(statistics.median(samples))
        scores = matrix @ qv
        ranking = np.argsort(-scores, kind="stable")
        rank = _first_hit(ranking, passages, expect)
        top = passages[int(ranking[0])]
        per_query.append({"lang": lang, "q": question, "rank": rank, "top1_doc": top["doc_id"], "top1_score": round(float(scores[ranking[0]]), 3)})
    result["query_ms_median"] = round(statistics.median(latencies) * 1e3, 1)
    result["query_ms_max"] = round(max(latencies) * 1e3, 1)
    for lang in ("ja", "en", "all"):
        ranks = [q["rank"] for q in per_query if lang in ("all", q["lang"])]
        if not ranks:
            continue
        result[lang] = {
            "n": len(ranks),
            "r@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            "r@3": round(sum(r is not None and r <= 3 for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    result["queries"] = per_query
    return result


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def _print_table(results: list[dict], n_passages: int, chunker: str) -> None:
    print(f"\n{n_passages} passages (chunker: {chunker}); quality = R@1 / R@3 / MRR")
    head = f"{'model':52} {'dim':>4} {'JA':>17} {'EN':>17} {'psg/s':>7} {'q ms':>6} {'load s':>6} {'disk MB':>7} {'RSS MB':>6} {'tok max':>7} {'trunc':>6}"
    print(head)
    print("-" * len(head))
    for r in results:
        if "error" in r:
            print(f"{r['model']:52} ERROR {r['error']}")
            continue
        quality = [" / ".join(f"{r[lang][k]:.2f}" for k in ("r@1", "r@3", "mrr")) if lang in r else "-" for lang in ("ja", "en")]
        print(
            f"{r['model']:52} {r['dim']:>4} {quality[0]:>17} {quality[1]:>17} {r['passages_per_s']:>7} "
            f"{r['query_ms_median']:>6} {r['load_s']:>6} {r.get('disk_mb', 0):>7} {r['peak_rss_mb']:>6} "
            f"{r.get('tokens_max', '-'):>7} {r.get('truncated_at_limit', 0):>6.1%}"
        )
    for r in results:
        misses = [q for q in r.get("queries", []) if q["rank"] != 1]
        if misses:
            print(f"\n{r['model']}: not at rank 1")
            for q in misses:
                print(f"  [{q['lang']}] rank={q['rank']} top1={q['top1_doc']}  {q['q']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--models", default=DEFAULT_MODEL, help="comma-separated model ids, 'hash', or 'all'")
    parser.add_argument("--queries", type=Path, help="JSON query set (default: built-in fixture queries)")
    parser.add_argument("--chunker", choices=("auto", "kb", "fallback", "sentences"), default="auto")
    parser.add_argument("--repeat", type=int, default=1000, help="passages in the throughput run")
    parser.add_argument("--json", type=Path, help="write full results here")
    parser.add_argument("--one", help=argparse.SUPPRESS)  # internal: run one model, print JSON
    parser.add_argument("--passages-file", type=Path, help=argparse.SUPPRESS)  # internal
    args = parser.parse_args()

    if args.passages_file:
        passages, chunker = json.loads(args.passages_file.read_text(encoding="utf-8")), "parent"
    else:
        passages, chunker = load_passages(args.corpus, args.chunker)
    if not passages:
        sys.exit(f"no *.md documents under {args.corpus}")
    queries = QUERIES
    if args.queries:
        queries = [(q["lang"], q["q"], [tuple(e) for e in q["expect"]]) for q in json.loads(args.queries.read_text(encoding="utf-8"))]

    if args.one:
        print("RESULT " + json.dumps(run_model(args.one, passages, queries, args.repeat), ensure_ascii=False))
        return

    models = [*MODEL_SPECS, "hash"] if args.models == "all" else [m.strip() for m in args.models.split(",")]
    unknown = [m for m in models if m != "hash" and m not in MODEL_SPECS]
    if unknown:
        sys.exit(f"unknown models {unknown}; known: {[*MODEL_SPECS, 'hash']}")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        handoff = Path(tmp) / "passages.json"
        handoff.write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")
        for model in models:
            print(f"[bench] {model} ...", file=sys.stderr)
            command = [sys.executable, __file__, *sys.argv[1:], "--one", model, "--passages-file", str(handoff)]
            proc = subprocess.run(command, capture_output=True, text=True)
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if line is None:
                results.append({"model": model, "error": (proc.stderr.strip().splitlines() or ["no output"])[-1]})
            else:
                results.append(json.loads(line[len("RESULT "):]))
    _print_table(results, len(passages), chunker)
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nfull results: {args.json}")


if __name__ == "__main__":
    main()
