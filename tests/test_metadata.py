import json
import logging
from dataclasses import asdict
from pathlib import Path

import pytest

from kb.metadata import MetadataError, load_corpus, parse_document
from kb.models import REQUIRED_FRONT_MATTER
from sakura_guardian.config import DEMO_CORPUS_ROOT

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = DEMO_CORPUS_ROOT / "acme"
BAD_CORPUS = FIXTURES / "metadata" / "bad_corpus"

FRONT_MATTER = {
    "id": "DOC-001",
    "source": "email",
    "doc_type": "email",
    "date": "2026-11-10",
    "author": "佐藤 健",
    "author_role": "営業",
    "project": "テスト案件",
    "access": "all",
}


def write_doc(root: Path, name: str = "doc.md", body: str = "本文。\n", raw: bytes | None = None, **overrides) -> Path:
    """Write a corpus file; ``overrides`` replace front-matter lines (None drops the key)."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw is None:
        values = {**FRONT_MATTER, **overrides}
        lines = [f"{key}: {value}" for key, value in values.items() if value is not None]
        raw = ("---\n" + "\n".join(lines) + "\n---\n" + body).encode("utf-8")
    path.write_bytes(raw)
    return path


# -- the sample corpus -------------------------------------------------------


def test_fixture_corpus_loads_sorted_by_id():
    docs = load_corpus(CORPUS)
    assert [doc.id for doc in docs] == [
        "CHT-20261119-01",
        "EML-20261112-02",
        "EML-20261118-01",
        "MEM-20261120-01",
        "MIN-20261110-01",
        "SPC-20261105-01",
    ]
    by_id = {doc.id: doc for doc in docs}
    assert {doc.source for doc in docs} == {"email", "document", "chat", "minutes"}
    assert by_id["MIN-20261110-01"].date == "2026-11-10"
    assert by_id["MEM-20261120-01"].access == "manager"
    assert by_id["MEM-20261120-01"].doc_type == "memo"
    assert by_id["EML-20261118-01"].author == "佐藤 健"
    assert by_id["EML-20261118-01"].author_role == "営業"
    assert by_id["EML-20261112-02"].project == "社内ポータル刷新"
    assert by_id["SPC-20261105-01"].path == "documents/SPC-20261105-01.md"


def test_fixture_bodies_are_the_file_text_after_the_front_matter():
    for doc in load_corpus(CORPUS):
        raw = (CORPUS / doc.path).read_text(encoding="utf-8")
        assert raw.endswith(doc.body)
        assert raw[: -len(doc.body)].rstrip("\n").endswith("---")
        assert not doc.body.startswith("---")
    by_id = {doc.id: doc for doc in load_corpus(CORPUS)}
    assert by_id["EML-20261118-01"].body.startswith("From: 佐藤 健 <sato@vendor.example>\n")
    assert by_id["CHT-20261119-01"].body.startswith("[2026-11-19 10:32] 田中 美咲:")


def test_fixture_titles_follow_the_fallback_chain():
    by_id = {doc.id: doc for doc in load_corpus(CORPUS)}
    assert by_id["SPC-20261105-01"].title == "GPUサーバ導入 技術仕様書 v1.2"  # front-matter title
    assert by_id["EML-20261118-01"].title == "【重要】GPUサーバ納期変更のご連絡"  # Subject: line
    assert by_id["MIN-20261110-01"].title == "架空商事 GPUサーバ導入案件 第3回定例会議 議事録"  # first heading
    assert by_id["MEM-20261120-01"].title == "価格方針メモ(社外秘・管理職限定)"
    assert by_id["CHT-20261119-01"].title == "CHT-20261119-01"  # nothing else: the id


def test_fixture_extra_keys_are_kept():
    by_id = {doc.id: doc for doc in load_corpus(CORPUS)}
    assert by_id["CHT-20261119-01"].extra == {"channel": "#kaku-shoji-gpu"}
    assert by_id["SPC-20261105-01"].extra == {"version": "1.2"}
    assert by_id["MIN-20261110-01"].extra == {}


def test_documents_serialise_to_json():
    for doc in load_corpus(CORPUS):
        json.dumps(asdict(doc), ensure_ascii=False)


# -- validation --------------------------------------------------------------


def test_strict_load_reports_every_problem_file_at_once():
    with pytest.raises(MetadataError) as excinfo:
        load_corpus(BAD_CORPUS)
    problems = excinfo.value.problems
    by_path: dict[str, list[str]] = {}
    for path, reason in problems:
        by_path.setdefault(path, []).append(reason)

    assert set(by_path) == {
        "bad_date.md",
        "bad_source.md",
        "missing_key.md",
        "no_front_matter.md",
        "nested/dup_b.md",
    }
    assert "author" in by_path["missing_key.md"][0] and "access" in by_path["missing_key.md"][0]
    assert "date" in by_path["bad_date.md"][0]
    assert "source" in by_path["bad_source.md"][0]
    assert "front-matter" in by_path["no_front_matter.md"][0]
    assert "duplicate id 'DUP-001'" in by_path["nested/dup_b.md"][0]
    assert "nested/dup_a.md" in by_path["nested/dup_b.md"][0]
    message = str(excinfo.value)
    for path in by_path:
        assert path in message


def test_non_strict_load_skips_bad_files_with_one_warning_each(caplog):
    with caplog.at_level(logging.WARNING, logger="kb.metadata"):
        docs = load_corpus(BAD_CORPUS, strict=False)
    assert [doc.id for doc in docs] == ["DUP-001", "OK-001"]
    assert next(doc for doc in docs if doc.id == "DUP-001").path == "nested/dup_a.md"
    warned = "\n".join(record.getMessage() for record in caplog.records)
    for name in ("bad_date.md", "bad_source.md", "missing_key.md", "no_front_matter.md", "nested/dup_b.md"):
        assert name in warned
    assert len(caplog.records) == 5


def test_good_file_in_bad_corpus_is_normalised():
    doc = parse_document(BAD_CORPUS / "ok.md", BAD_CORPUS)
    assert (doc.source, doc.date, doc.title) == ("document", "2026-11-10", "正常な文書")


@pytest.mark.parametrize("key", REQUIRED_FRONT_MATTER)
def test_each_required_key_is_enforced(tmp_path, key):
    for value in (None, "", '"  "', "null"):
        path = write_doc(tmp_path, **{key: value})
        with pytest.raises(MetadataError) as excinfo:
            parse_document(path, tmp_path)
        assert key in str(excinfo.value)
        assert "doc.md" in str(excinfo.value)


def test_one_file_reports_all_of_its_problems(tmp_path):
    path = write_doc(tmp_path, date="someday", source="wiki", access=None)
    with pytest.raises(MetadataError) as excinfo:
        parse_document(path, tmp_path)
    text = str(excinfo.value)
    assert "access" in text and "date" in text and "source" in text
    assert len(excinfo.value.problems) == 3


@pytest.mark.parametrize(
    "written",
    ["2026-11-10", "2026/11/10", "2026年11月10日", "2026年11月10日(火)", "2026-11-10 14:00", "'2026/11/10'", "20261110", "2026-1-5"],
)
def test_date_spellings_are_normalised_to_iso(tmp_path, written):
    doc = parse_document(write_doc(tmp_path, date=written), tmp_path)
    assert doc.date == ("2026-01-05" if written == "2026-1-5" else "2026-11-10")


@pytest.mark.parametrize("written", ["Nov 10", "2026-13-01", "2026-02-30", "10/11/2026", "11/10", "来週"])
def test_unparseable_dates_are_rejected(tmp_path, written):
    with pytest.raises(MetadataError, match="date"):
        parse_document(write_doc(tmp_path, date=written), tmp_path)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("emails", "email"),
        ("Email", "email"),
        ("documents", "document"),
        ("document", "document"),
        ("chats", "chat"),
        ("minutes", "minutes"),
        ("議事録", "minutes"),
    ],
)
def test_source_spellings_are_normalised(tmp_path, written, expected):
    assert parse_document(write_doc(tmp_path, source=written), tmp_path).source == expected


def test_values_are_coerced_to_str_as_written(tmp_path):
    doc = parse_document(write_doc(tmp_path, id="0123", project="2027", access=" Manager "), tmp_path)
    assert doc.id == "0123"  # not re-typed to an int
    assert doc.project == "2027"
    assert doc.access == "manager"
    assert all(isinstance(getattr(doc, key), str) for key in REQUIRED_FRONT_MATTER)


def test_bom_and_crlf_are_tolerated(tmp_path):
    text = "---\n" + "\n".join(f"{k}: {v}" for k, v in FRONT_MATTER.items()) + "\n---\n# 見出し\n\n本文1行目\n本文2行目\n"
    raw = b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8")
    doc = parse_document(write_doc(tmp_path, raw=raw), tmp_path)
    assert doc.id == "DOC-001"
    assert doc.body == "# 見出し\n\n本文1行目\n本文2行目\n"
    assert doc.title == "見出し"


def test_body_is_not_stripped_or_rewritten(tmp_path):
    body = "\n  先頭に空行と字下げ。  \n\n---\n\n水平線の後ろ。\n\n\n"
    doc = parse_document(write_doc(tmp_path, body=body), tmp_path)
    assert doc.body == body


def test_extra_keys_keep_their_types_and_stay_json_serialisable(tmp_path):
    lines = [f"{k}: {v}" for k, v in FRONT_MATTER.items()]
    lines += ["title: 題名", "to: [山本 部長, 田中 美咲]", "revised: 2026-11-12", "pinned: true", "version: 3"]
    raw = ("---\n" + "\n".join(lines) + "\n---\n本文\n").encode("utf-8")
    doc = parse_document(write_doc(tmp_path, raw=raw), tmp_path)
    assert doc.title == "題名"
    assert doc.extra == {"to": ["山本 部長", "田中 美咲"], "revised": "2026-11-12", "pinned": True, "version": 3}
    json.dumps(doc.extra)


def test_title_falls_back_to_japanese_subject_line(tmp_path):
    doc = parse_document(write_doc(tmp_path, body="差出人: 佐藤 健\n件名: 納期の件\n\n本文\n"), tmp_path)
    assert doc.title == "納期の件"


def test_path_is_posix_and_relative_to_the_corpus_root(tmp_path):
    path = write_doc(tmp_path, name="emails/2026/doc.md")
    assert parse_document(path, tmp_path).path == "emails/2026/doc.md"


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"no front matter at all\n",
        b"---\nid: X\nnever closed\n",
        b"---\n- just\n- a list\n---\nbody\n",
        b"---\nid: [unclosed\n---\nbody\n",
        b"---\nid: \xff\xfe\n---\nbody\n",
    ],
)
def test_malformed_files_raise_metadata_error_not_a_crash(tmp_path, raw):
    with pytest.raises(MetadataError) as excinfo:
        parse_document(write_doc(tmp_path, raw=raw), tmp_path)
    assert "doc.md" in str(excinfo.value)


def test_missing_corpus_root_is_an_error_in_both_modes(tmp_path):
    for strict in (True, False):
        with pytest.raises(MetadataError):
            load_corpus(tmp_path / "nope", strict=strict)


def test_empty_corpus_is_an_empty_list(tmp_path):
    assert load_corpus(tmp_path) == []


def test_unknown_access_level_loads_but_warns(tmp_path, caplog):
    write_doc(tmp_path, access="confidential")
    with caplog.at_level(logging.WARNING, logger="kb.metadata"):
        docs = load_corpus(tmp_path)
    assert docs[0].access == "confidential"
    assert "confidential" in caplog.text and "no role can read" in caplog.text
