"""kb.chunker: a document becomes passages of at most MAX_CHARS, one section each where possible."""

from __future__ import annotations

import pytest

from kb.chunker import MAX_CHARS, chunk_document
from kb.metadata import load_corpus
from kb.models import Document
from sakura_guardian.demo import DEMO_DOCUMENTS

SENTENCE = "これは長い段落の中にある一つの文であり、途中で切られてはならない。"  # 33 characters


def make_doc(body: str, **overrides) -> Document:
    fields = dict(
        id="DOC-1", source="document", doc_type="memo", date="2026-11-01", author="田中 美咲",
        project="架空商事 GPUサーバ導入案件", title="DOC-1", body=body, path="x/DOC-1.md",
    )  # fmt: skip
    return Document(**{**fields, **overrides})


def sample(doc_id: str) -> Document:
    return {doc.id: doc for doc in load_corpus(DEMO_DOCUMENTS / "acme")}[doc_id]


def squash(text: str) -> str:
    return "".join(text.split())


def passage_with(doc: Document, needle: str):
    (chunk,) = [chunk for chunk in chunk_document(doc) if needle in chunk.text]
    return chunk


# --------------------------------------------------------------------------- every document


@pytest.mark.parametrize("client", ["acme", "harbor"])
def test_sample_documents_lose_no_text_and_no_passage_is_too_long(client):
    for doc in load_corpus(DEMO_DOCUMENTS / client):
        chunks = chunk_document(doc)
        assert squash("".join(chunk.text for chunk in chunks)) == squash(doc.body)
        assert all(0 < len(chunk.text) <= MAX_CHARS for chunk in chunks)
        assert [chunk.chunk_id for chunk in chunks] == [f"{doc.id}#{seq:03d}" for seq in range(len(chunks))]
        assert all(chunk.doc_id == doc.id and chunk.embed_text.endswith("\n" + chunk.text) for chunk in chunks)


@pytest.mark.parametrize("body", ["", "   ", "\n\n \t\n", "　\n"])
def test_an_empty_or_blank_body_gives_no_passages(body):
    assert chunk_document(make_doc(body)) == []


# --------------------------------------------------------------------------- sections


def test_each_section_of_the_minutes_is_its_own_passage():
    decisions = passage_with(sample("MIN-20261110-01"), "## 3. 決定事項")
    assert decisions.text.startswith("## 3. 決定事項")
    assert decisions.text.count("\n- ") == 3 and "アクションアイテム" not in decisions.text


def test_the_power_requirement_in_the_middle_of_the_spec_is_one_passage_indexed_under_its_section():
    power = passage_with(sample("SPC-20261105-01"), "単相200V 30A")
    assert power.text.startswith("### 3.2 電源") and "NEMA L6-30" in power.text and "冷却" not in power.text
    header, text = power.embed_text.split("\n", 1)
    assert header == "架空商事 GPUサーバ導入案件 | GPUサーバ導入 技術仕様書 v1.2 | 3. 設置要件 > 3.2 電源"
    assert text == power.text


def test_a_table_stays_whole_under_its_heading():
    actions = passage_with(sample("MIN-20261110-01"), "アクションアイテム")
    assert actions.text.startswith("## 4. アクションアイテム")
    assert [line for line in actions.text.splitlines() if line.startswith("|")][0] == "| 担当 | 内容 | 期限 |"
    assert actions.text.count("\n|") == 5  # header row, rule, three rows


def test_a_heading_with_too_little_under_it_stays_with_what_follows():
    doc = make_doc("## 2. 議論の内容\n\n### 2.1 機器構成\n\n" + SENTENCE * 3 + "\n\n### 2.2 納期\n\n" + SENTENCE * 3)
    first, second = chunk_document(doc)
    assert first.text.startswith("## 2. 議論の内容\n\n### 2.1 機器構成\n\n")
    assert second.text.startswith("### 2.2 納期")
    assert second.embed_text.splitlines()[0].endswith("2. 議論の内容 > 2.2 納期")


def test_the_index_header_does_not_repeat_itself_or_show_an_id_only_title():
    minutes = chunk_document(sample("MIN-20261110-01"))[0]
    assert minutes.embed_text.splitlines()[0] == "架空商事 GPUサーバ導入案件 第3回定例会議 議事録"  # the title names the project
    chat = chunk_document(sample("CHT-20261119-01"))[0]
    assert chat.embed_text.splitlines()[0] == "架空商事 GPUサーバ導入案件"  # no title but the id


# --------------------------------------------------------------------------- text longer than a passage


def test_a_long_section_is_split_between_paragraphs():
    paragraphs = [SENTENCE * 4 for _ in range(6)]  # 6 x 132 characters
    chunks = chunk_document(make_doc("## 長い節\n\n" + "\n\n".join(paragraphs)))
    assert len(chunks) == 2 and all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    for chunk in chunks:
        assert all(part in paragraphs or part == "## 長い節" for part in chunk.text.split("\n\n"))


def test_a_long_paragraph_is_split_after_sentence_ends():
    chunks = chunk_document(make_doc(SENTENCE * 40))  # one paragraph of 1320 characters
    assert len(chunks) == 3 and all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    assert all(chunk.text.startswith("これは") and chunk.text.endswith("ならない。") for chunk in chunks)


def test_a_long_chat_is_split_between_messages():
    lines = [f"[2026-11-19 10:{minute:02d}] 田中 美咲: {SENTENCE}" for minute in range(20)]
    chunks = chunk_document(make_doc("\n".join(lines), source="chat"))
    assert len(chunks) > 1 and all(len(chunk.text) <= MAX_CHARS for chunk in chunks)
    assert [line for chunk in chunks for line in chunk.text.split("\n")] == lines


def test_text_with_no_break_at_all_is_cut_to_fit():
    chunks = chunk_document(make_doc("あ" * 1200))
    assert [len(chunk.text) for chunk in chunks] == [500, 500, 200]
