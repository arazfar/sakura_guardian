"""kb.check: a sound graph reports nothing; each kind of damage is reported."""

import functools
import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from kb import check
from kb.chunker import chunk_document
from kb.embedder import HashEmbedder, get_embedder
from kb.ingest import ingest
from kb.metadata import load_corpus
from kb.store import client_db_path
from sakura_guardian.config import DEMO_CORPUS_ROOT

FIXTURES = DEMO_CORPUS_ROOT / "acme"
GOLDEN = Path(__file__).parent / "fixtures" / "golden.json"  # the demo questions for the fixture corpus
CLIENT = "架空商事"
DOC = "MIN-20261110-01"
CHUNK = f"chunk:{DOC}#003"  # a chunk in the middle of the minutes
OTHER = f"chunk:{DOC}#004"


def _build(tmp_path, embedder) -> Path:
    """A data folder holding one client's graph, built from the fixture corpus."""
    root = tmp_path / "clients"
    shutil.copytree(FIXTURES, root / CLIENT)
    ingest(root / CLIENT, tmp_path / "data", embedder)
    return tmp_path / "data"


@pytest.fixture
def data(tmp_path):
    return _build(tmp_path, HashEmbedder())


@pytest.fixture
def hash_backend(monkeypatch):
    """Make ``get_embedder()`` (what the command line uses) return the HashEmbedder."""
    monkeypatch.setenv("EMBED_BACKEND", "hash")


def _sql(data, sql, *params):
    conn = sqlite3.connect(client_db_path(data, CLIENT))
    try:
        with conn:
            return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _chunk(data, node_id=CHUNK) -> dict:
    ((props,),) = _sql(data, "SELECT props FROM nodes WHERE id = ?", node_id)
    return json.loads(props)


def _rewrite_chunk(data, node_id=CHUNK, **changes) -> None:
    props = {**_chunk(data, node_id), **changes}
    _sql(data, "UPDATE nodes SET props = ? WHERE id = ?", json.dumps(props, ensure_ascii=False), node_id)


def _body(data, doc_id=DOC) -> str:
    ((body,),) = _sql(data, "SELECT body FROM doc_bodies WHERE doc_id = ?", doc_id)
    return body


def _vector(data, node_id=CHUNK) -> np.ndarray:
    ((blob,),) = _sql(data, "SELECT vec FROM embeddings WHERE node_id = ?", node_id)
    return np.frombuffer(blob, dtype="<f4")


def _set_vector(data, vec, node_id=CHUNK) -> None:
    _sql(data, "UPDATE embeddings SET vec = ? WHERE node_id = ?", np.asarray(vec, dtype="<f4").tobytes(), node_id)


def _reported(problems: list[str], fragment: str) -> bool:
    return any(fragment in problem for problem in problems)


# --------------------------------------------------------------------------- stored graph


def test_a_freshly_built_graph_has_no_problems(data):
    assert check.check_graph(data, CLIENT, HashEmbedder()) == []


def test_chunk_text_that_is_not_the_span_of_its_document_is_reported(data):
    _rewrite_chunk(data, char_start=_chunk(data)["char_start"] + 1)
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert _reported(problems, f"{CHUNK}: text is not body["), problems


def test_overlapping_chunks_are_reported(data):
    start = _chunk(data, f"chunk:{DOC}#002")["char_end"] - 2
    _rewrite_chunk(data, char_start=start, text=_body(data)[start : _chunk(data)["char_end"]])
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert _reported(problems, f"{CHUNK}: overlaps chunk:{DOC}#002"), problems


def test_document_text_that_is_in_no_chunk_is_reported(data):
    chunk = _chunk(data)
    _rewrite_chunk(data, char_end=chunk["char_end"] - 1, text=chunk["text"][:-1])
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert _reported(problems, f"{DOC}: 1 non-space character(s) are in no chunk"), problems


def test_chunks_the_chunker_no_longer_produces_are_reported(data, monkeypatch):
    # The chunker was changed after this graph was built: the stored spans are stale.
    monkeypatch.setattr(check, "chunk_document", functools.partial(chunk_document, max_chars=120))
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert _reported(problems, "differ from what the chunker produces now"), problems


def test_a_chunk_without_a_vector_is_reported(data):
    _sql(data, "DELETE FROM embeddings WHERE node_id = ?", CHUNK)
    assert check.check_graph(data, CLIENT, HashEmbedder()) == [f"{CHUNK}: chunk has no vector"]


def test_a_vector_for_something_that_is_not_a_chunk_is_reported(data):
    _sql(data, "INSERT INTO embeddings (node_id, vec) VALUES (?, ?)", f"doc:{DOC}", _vector(data).tobytes())
    assert check.check_graph(data, CLIENT, HashEmbedder()) == [f"doc:{DOC}: vector for a node that is not a chunk"]


def test_a_vector_of_the_wrong_size_is_reported(data):
    _set_vector(data, _vector(data)[:10])
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert problems == [f"{CHUNK}: vector has 40 bytes, expected 4096 (dim 1024)"]


@pytest.mark.parametrize("damage", [lambda vec: vec * 2, lambda vec: np.full_like(vec, np.nan)])
def test_a_vector_that_is_not_a_finite_unit_vector_is_reported(data, damage):
    _set_vector(data, damage(_vector(data)))
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert len(problems) == 1 and _reported(problems, f"{CHUNK}: vector is not a finite unit vector"), problems


def test_a_vector_that_is_not_the_encoding_of_its_chunk_is_reported(data):
    # Two chunks hold each other's vectors: both are valid unit vectors, both are wrong.
    mine, theirs = _vector(data), _vector(data, OTHER)
    _set_vector(data, theirs)
    _set_vector(data, mine, OTHER)
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert len(problems) == 2, problems
    assert _reported(problems, f"{CHUNK}: stored vector differs from a fresh encoding")
    assert _reported(problems, f"{OTHER}: stored vector differs from a fresh encoding")


def test_an_index_built_with_another_embedder_is_reported_not_compared(data):
    problems = check.check_graph(data, CLIENT, HashEmbedder(dim=512))
    assert len(problems) == 1, problems
    assert _reported(problems, "indexed with 'hash:char-ngram-v1:1024' but the current embedder is 'hash:char-ngram-v1:512'")


def test_a_chunk_without_a_keyword_row_is_reported(data):
    _sql(data, "DELETE FROM chunk_terms WHERE node_id = ?", CHUNK)
    assert check.check_graph(data, CLIENT, HashEmbedder()) == [f"{CHUNK}: chunk has no keyword-index row"]


def test_keyword_terms_that_are_not_the_tokenisation_of_the_chunk_are_reported(data):
    _sql(data, "UPDATE chunk_terms SET terms = ? WHERE node_id = ?", "納期 期は", CHUNK)
    problems = check.check_graph(data, CLIENT, HashEmbedder())
    assert problems == [f"{CHUNK}: keyword terms differ from a fresh tokenisation of the chunk"]


# --------------------------------------------------------------------------- golden questions

MEMO = "MEM-20261120-01"  # access: manager
SPEC = "SPC-20261105-01"


def test_golden_reports_where_the_expected_chunk_ranks_in_each_search(data):
    golden = [{"q": "値引き率は?", "expect": [[MEMO, "値引き率は最大12%"]]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert problems == []
    assert rows == [
        {
            "q": "値引き率は?",
            "role": "管理職",
            "doc_id": MEMO,
            "needle": "値引き率は最大12%",
            "absent": False,
            "vector_rank": 1,
            "keyword_rank": 1,
        }
    ]


def test_an_expected_chunk_outside_the_top_k_of_both_searches_is_a_problem(data):
    golden = [{"q": "値引き率は?", "expect": [[SPEC, "単相200V 30A"]]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden, top_k=1)
    assert rows[0]["vector_rank"] > 1 and rows[0]["keyword_rank"] is None  # shares no term with the question
    assert len(problems) == 1 and _reported(problems, f"{SPEC} '単相200V 30A' is outside the top 1"), problems


def test_an_expected_chunk_inside_the_top_k_of_one_search_is_enough(data):
    golden = [{"q": "値引き率は?", "expect": [[SPEC, "単相200V 30A"]]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden, top_k=100)
    assert problems == [] and rows[0]["keyword_rank"] is None


def test_an_expectation_that_matches_no_chunk_is_a_problem(data):
    golden = [{"q": "納期は?", "expect": [[DOC, "この文はどこにもない"]]}]
    _, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert problems == [f"'納期は?': no chunk of {DOC} contains 'この文はどこにもない'"]


def test_a_restricted_document_is_absent_for_a_role_that_may_not_read_it(data):
    golden = [{"q": "値引き率は?", "role": "技術", "absent": [MEMO]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert problems == []
    assert rows == [
        {
            "q": "値引き率は?",
            "role": "技術",
            "doc_id": MEMO,
            "needle": None,
            "absent": True,
            "vector_rank": None,
            "keyword_rank": None,
        }
    ]


def test_a_document_that_should_be_absent_but_is_readable_is_a_problem(data):
    golden = [{"q": "値引き率は?", "role": "管理職", "absent": [MEMO]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert rows[0]["keyword_rank"] == 1
    assert problems == [f"'値引き率は?' as 管理職: {MEMO} must not be readable, but it is"]


def test_an_absent_document_that_is_not_in_the_graph_is_a_problem(data):
    golden = [{"q": "値引き率は?", "role": "技術", "absent": ["MEM-TYPO"]}]
    _, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert problems == ["'値引き率は?': MEM-TYPO is not in the graph, so its absence proves nothing"]


def test_an_unknown_role_is_a_problem(data):
    golden = [{"q": "納期は?", "role": "社長", "expect": [[DOC, "納期は2027年2月15日"]]}]
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden)
    assert rows == [] and problems == ["'納期は?': unknown role '社長'"]


def test_the_fixture_golden_file_matches_the_fixture_corpus(data):
    # top_k=100: every readable chunk counts, so this fails only on a stale
    # expectation or on a restricted document that a role can reach.
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    rows, problems = check.check_golden(data, CLIENT, HashEmbedder(), golden, top_k=100)
    assert problems == []
    assert len(rows) == sum(len(entry["expect"]) + len(entry.get("absent", ())) for entry in golden)


@pytest.mark.model
def test_the_real_model_builds_a_sound_graph_that_reaches_every_golden_chunk(tmp_path, monkeypatch):
    for key in [key for key in os.environ if key.startswith("EMBED_")]:
        monkeypatch.delenv(key)
    embedder = get_embedder()  # defaults: local backend, default model
    data = _build(tmp_path, embedder)
    assert check.check_graph(data, CLIENT, embedder) == []
    _, problems = check.check_golden(data, CLIENT, embedder, json.loads(GOLDEN.read_text(encoding="utf-8")))
    assert problems == []


# --------------------------------------------------------------------------- show + command line


def test_show_prints_each_chunk_of_a_document_as_it_is_encoded(data):
    text = check.show(data, CLIENT, DOC)
    (doc,) = [doc for doc in load_corpus(FIXTURES) if doc.id == DOC]
    chunks = chunk_document(doc)
    assert len(chunks) == 7
    for chunk in chunks:
        assert f"{chunk.chunk_id}  body[{chunk.char_start}:{chunk.char_end}]" in text
        assert chunk.embed_text in text


def test_show_rejects_a_document_that_is_not_in_the_graph(data):
    with pytest.raises(ValueError, match="no document 'NOPE-1' in client '架空商事'"):
        check.show(data, CLIENT, "NOPE-1")


def _golden_file(tmp_path, entries) -> str:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_cli_reports_a_sound_graph(data, hash_backend, capsys):
    check.main(["--client", CLIENT, "--data", str(data)])
    out = capsys.readouterr().out
    assert "架空商事: 6 docs, 21 chunks, dim 1024, hash:char-ngram-v1:1024" in out
    assert out.rstrip().endswith("OK")


def test_cli_lists_the_problems_and_exits_1(data, hash_backend, capsys):
    _sql(data, "DELETE FROM embeddings WHERE node_id = ?", CHUNK)
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--client", CLIENT, "--data", str(data)])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "FAILED: 1 problem(s)" in out and f"{CHUNK}: chunk has no vector" in out


def test_cli_prints_where_each_golden_expectation_ranks(data, hash_backend, tmp_path, capsys):
    golden = _golden_file(
        tmp_path,
        [
            {"q": "値引き率は?", "expect": [[MEMO, "値引き率は最大12%"]]},
            {"q": "値引き率は?", "role": "技術", "absent": [MEMO]},
        ],
    )
    check.main(["--client", CLIENT, "--data", str(data), "--golden", golden])
    out = capsys.readouterr().out
    assert f"    1     1  管理職  値引き率は? -> {MEMO} '値引き率は最大12%'" in out
    assert f"    -     -  技術  値引き率は? -> {MEMO} must be absent" in out
    assert out.rstrip().endswith("OK")


def test_cli_exits_1_when_a_golden_chunk_is_outside_the_top_k(data, hash_backend, tmp_path, capsys):
    golden = _golden_file(tmp_path, [{"q": "値引き率は?", "expect": [[SPEC, "単相200V 30A"]]}])
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--client", CLIENT, "--data", str(data), "--golden", golden, "--top-k", "1"])
    assert exit_info.value.code == 1
    assert "is outside the top 1" in capsys.readouterr().out


def test_cli_with_another_embedder_reports_it_and_does_not_run_golden(tmp_path, hash_backend, capsys):
    data = _build(tmp_path, HashEmbedder(dim=512))
    golden = _golden_file(tmp_path, [{"q": "値引き率は?", "expect": [[MEMO, "値引き率は最大12%"]]}])
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--client", CLIENT, "--data", str(data), "--golden", golden])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "indexed with 'hash:char-ngram-v1:512'" in out and "golden questions not run" in out


def test_cli_show_prints_the_document_without_loading_an_embedder(data, monkeypatch, capsys):
    monkeypatch.setenv("EMBED_BACKEND", "no-such-backend")  # would fail loudly if an embedder were requested
    check.main(["--client", CLIENT, "--data", str(data), "--show", DOC])
    assert f"{DOC}#006  body[" in capsys.readouterr().out


def test_cli_rejects_a_client_that_has_no_graph(data, hash_backend, capsys):
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--client", "未登録", "--data", str(data)])
    assert exit_info.value.code == 2
    assert "knowledge base not found" in capsys.readouterr().err
