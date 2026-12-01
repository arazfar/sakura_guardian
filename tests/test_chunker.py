"""Tests for kb.chunker.

Documents are built with a small local loader instead of kb.metadata, so the
chunker can be tested on its own.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from kb.chunker import chunk_document
from kb.models import REQUIRED_FRONT_MATTER, Chunk, Document
from sakura_guardian.config import DEMO_CORPUS_ROOT

CORPUS = DEMO_CORPUS_ROOT / "acme"
FIXTURE_IDS = [
    "CHT-20261119-01",
    "EML-20261112-02",
    "EML-20261118-01",
    "MEM-20261120-01",
    "MIN-20261110-01",
    "SPC-20261105-01",
]


# --------------------------------------------------------------------------- helpers


def load_doc(doc_id: str) -> Document:
    (path,) = CORPUS.rglob(f"{doc_id}.md")
    _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = yaml.safe_load(front)
    title = meta.get("title")
    if not title:
        for line in body.splitlines():
            if line.startswith("# ") or line.startswith("Subject:"):
                title = line.split(" ", 1)[1].strip()
                break
    known = {key: str(meta[key]) for key in REQUIRED_FRONT_MATTER if key != "date"}
    return Document(
        **known,
        date=str(meta["date"]),
        title=title or meta["id"],
        body=body,
        path=path.relative_to(CORPUS).as_posix(),
        extra={k: v for k, v in meta.items() if k not in REQUIRED_FRONT_MATTER and k != "title"},
    )


def make_doc(body: str, source: str = "document", **overrides) -> Document:
    fields = dict(
        id="DOC-1",
        source=source,
        doc_type=source,
        date="2026-11-01",
        author="田中 美咲",
        author_role="技術",
        project="架空商事 GPUサーバ導入案件",
        access="all",
        title="DOC-1",
        body=body,
        path="x/DOC-1.md",
    )
    fields.update(overrides)
    return Document(**fields)


def check_invariants(doc: Document, chunks: list[Chunk], max_chars: int = 500) -> None:
    """Requirements 1, 2, 3 and 5: exact spans, order, coverage, size, ids."""
    covered = [0] * len(doc.body)
    previous_end = 0
    for seq, chunk in enumerate(chunks):
        assert chunk.seq == seq
        assert chunk.chunk_id == f"{doc.id}#{seq:03d}"
        assert chunk.doc_id == doc.id
        assert chunk.text == doc.body[chunk.char_start : chunk.char_end]
        assert chunk.text and chunk.text == chunk.text.strip()
        assert chunk.char_start >= previous_end, "spans overlap or are out of order"
        previous_end = chunk.char_end
        assert len(chunk.text) <= max_chars
        assert len(chunk.embed_text) <= max_chars
        assert chunk.embed_text.endswith(chunk.text)
        for i in range(chunk.char_start, chunk.char_end):
            covered[i] += 1
    for i, char in enumerate(doc.body):
        if not char.isspace():
            assert covered[i] == 1, f"character {i} ({char!r}) is in {covered[i]} chunks"


def chunk_with(chunks: list[Chunk], needle: str) -> Chunk:
    (found,) = [c for c in chunks if needle in c.text]
    return found


SENTENCE = "これは長い段落の中にある一つの文であり、途中で切られてはならない。"


# --------------------------------------------------------------------------- invariants


@pytest.mark.parametrize("doc_id", FIXTURE_IDS)
def test_fixture_invariants(doc_id):
    doc = load_doc(doc_id)
    chunks = chunk_document(doc)
    assert chunks
    check_invariants(doc, chunks)


@pytest.mark.parametrize("doc_id", FIXTURE_IDS)
@pytest.mark.parametrize("target,max_chars", [(1, 1), (10, 12), (40, 60), (150, 200), (900, 1000)])
def test_fixture_invariants_at_other_sizes(doc_id, target, max_chars):
    doc = load_doc(doc_id)
    chunks = chunk_document(doc, target_chars=target, max_chars=max_chars)
    check_invariants(doc, chunks, max_chars)


@pytest.mark.parametrize("doc_id", FIXTURE_IDS)
def test_deterministic(doc_id):
    doc = load_doc(doc_id)
    assert chunk_document(doc) == chunk_document(doc)


def test_rejects_non_positive_cap():
    with pytest.raises(ValueError):
        chunk_document(make_doc("本文"), max_chars=0)


# --------------------------------------------------------------------------- demo facts


def test_spec_power_requirement_is_one_chunk_in_power_section():
    chunks = chunk_document(load_doc("SPC-20261105-01"))
    chunk = chunk_with(chunks, "単相200V 30A")
    assert chunk.section == "3. 設置要件 > 3.2 電源"
    assert "NEMA L6-30" in chunk.text  # the whole 3.2 section
    assert "冷却" not in chunk.text and "ラックに集約" not in chunk.text  # and nothing else
    assert "3.2 電源" in chunk.embed_text and "技術仕様書" in chunk.embed_text


def test_minutes_decisions_are_one_chunk():
    chunks = chunk_document(load_doc("MIN-20261110-01"))
    chunk = chunk_with(chunks, "納期は2027年2月15日とする。")
    assert chunk.section == "3. 決定事項"
    assert chunk.text.startswith("## 3. 決定事項")
    assert "共有ストレージ容量を200TBに変更" in chunk.text
    assert "次回定例は11月24日" in chunk.text
    assert "アクションアイテム" not in chunk.text  # not padded with the next section


def test_email_delivery_date_change_is_not_split():
    chunks = chunk_document(load_doc("EML-20261118-01"))
    chunk = chunk_with(chunks, "2027年3月1日")
    assert "2027年2月15日" in chunk.text
    assert chunk.section == "【重要】GPUサーバ納期変更のご連絡"


# --------------------------------------------------------------------------- markdown


def test_bare_heading_is_merged_with_what_follows():
    chunks = chunk_document(load_doc("SPC-20261105-01"))
    chunk = chunk_with(chunks, "## 2. 機器構成")
    assert "### 2.1 計算ノード" in chunk.text
    assert chunk.section == "2. 機器構成 > 2.1 計算ノード"
    assert not any(c.text.lstrip("# ").count("\n") == 0 for c in chunks), "heading-only chunk"


def test_document_title_heading_is_not_part_of_the_section_path():
    chunks = chunk_document(load_doc("SPC-20261105-01"))
    assert chunks[0].text.startswith("# GPUサーバ導入 技術仕様書 v1.2")
    assert chunks[0].section == "1. 概要"
    assert chunk_document(load_doc("MIN-20261110-01"))[0].section == ""


def test_table_stays_with_its_heading_and_header_row():
    chunks = chunk_document(load_doc("MIN-20261110-01"))
    chunk = chunk_with(chunks, "| 担当 | 内容 | 期限 |")
    assert chunk.text.startswith("## 4. アクションアイテム")
    assert "| 山本部長 | データセンターの電源容量を確認 | 11/30 |" in chunk.text


def test_list_items_stay_together():
    chunks = chunk_document(load_doc("SPC-20261105-01"))
    chunk = chunk_with(chunks, "OSおよびドライバの更新")
    assert "ジョブスケジューラの設定" in chunk.text
    assert chunk.section == "4. 運用上の前提"


def test_short_intro_before_subsections_is_merged_forward():
    body = "## 3. 設置要件\n\n以下に設置要件を示す。\n\n### 3.1 ラック\n\n42Uラックを2本使用する。\n\n### 3.2 電源\n\n200V 30Aを4系統用意する。\n"
    chunks = chunk_document(make_doc(body))
    assert [c.section for c in chunks] == ["3. 設置要件 > 3.1 ラック", "3. 設置要件 > 3.2 電源"]
    assert "以下に設置要件を示す。" in chunks[0].text


def test_short_complete_section_is_not_merged_into_its_sibling():
    body = "## 決定事項\n\n- 納期は3月1日とする。\n\n## アクション\n\n- 佐藤: 見積もりを送付する。\n"
    chunks = chunk_document(make_doc(body, source="minutes"))
    assert [c.section for c in chunks] == ["決定事項", "アクション"]


def test_japanese_style_headings_are_recognised():
    body = "【決定事項】\n納期は3月1日とする。\n\n■ 次回予定\n11月24日に開催する。\n"
    chunks = chunk_document(make_doc(body, source="minutes"))
    assert [c.section for c in chunks] == ["決定事項", "次回予定"]
    assert chunks[0].text == "【決定事項】\n納期は3月1日とする。"


def test_long_paragraph_splits_only_at_sentence_ends():
    body = "## 背景\n\n" + SENTENCE * 40 + "\n"
    doc = make_doc(body)
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) > 2
    assert all(c.text.endswith("。") for c in chunks)
    assert all(c.section == "背景" for c in chunks)
    assert all(len(c.text) >= 300 for c in chunks), "pieces should be near the target size"


def test_sentence_end_keeps_closing_bracket():
    body = ("「" + "あ" * 58 + "。」") * 12
    doc = make_doc(body)
    chunks = chunk_document(doc, target_chars=100, max_chars=130)
    check_invariants(doc, chunks, 130)
    assert all(c.text.startswith("「") and c.text.endswith("。」") for c in chunks)


def test_long_section_is_split_on_paragraphs_without_tiny_leftover():
    paragraphs = [SENTENCE * 4 for _ in range(5)]  # 5 x 132 chars
    doc = make_doc("## 経緯\n\n" + "\n\n".join(paragraphs) + "\n\n以上。\n")
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) == 2
    assert chunks[-1].text.endswith("以上。")
    assert all("\n\n" in c.text for c in chunks)  # whole paragraphs, grouped


def test_oversize_table_splits_between_rows_and_keeps_header_in_embed_text():
    rows = [f"| 項目{i:02d} | これは{i}番目の行の説明文であり、それなりの長さがある | 備考{i} |" for i in range(40)]
    body = "## 一覧\n\n| 項目 | 説明 | 備考 |\n|---|---|---|\n" + "\n".join(rows) + "\n"
    doc = make_doc(body)
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) > 2
    assert chunks[0].text.startswith("## 一覧\n\n| 項目 | 説明 | 備考 |")
    for chunk in chunks:
        assert chunk.section == "一覧"
        assert "| 項目 | 説明 | 備考 |" in chunk.embed_text
        assert chunk.text.endswith("|") and chunk.text.lstrip("# 一覧\n").startswith("|")  # whole rows


def test_fenced_code_block_is_not_parsed_as_markdown():
    body = "## 設定\n\n```\n# not a heading\n\n| not | a table |\n```\n\n説明文。\n"
    chunks = chunk_document(make_doc(body))
    assert [c.section for c in chunks] == ["設定"]


# --------------------------------------------------------------------------- email


def test_short_email_is_one_chunk_with_subject_section():
    doc = load_doc("EML-20261112-02")
    (chunk,) = chunk_document(doc)
    assert chunk.text.startswith("From: 高橋 直樹")
    assert chunk.text.endswith("高橋")
    assert chunk.section == "社内ポータル 検証環境のメンテナンスについて"
    assert chunk.embed_text.startswith("社内ポータル刷新 | 社内ポータル 検証環境のメンテナンスについて\n")


def test_long_email_keeps_header_block_with_first_paragraphs():
    paragraphs = [SENTENCE * 3 for _ in range(8)]
    body = "From: 佐藤 健 <sato@vendor.example>\nTo: 山本 部長 <yamamoto@kaku-shoji.example>\n件名: 長いご連絡\n\n" + "\n\n".join(paragraphs) + "\n\n佐藤\n"
    doc = make_doc(body, source="email")
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) >= 2
    assert chunks[0].text.startswith("From:") and SENTENCE in chunks[0].text
    assert all(c.section == "長いご連絡" for c in chunks)
    assert chunks[-1].text.endswith("佐藤") and SENTENCE in chunks[-1].text  # signature not alone


def test_email_subject_with_full_width_colon():
    doc = make_doc("差出人\uff1a佐藤\n件名\uff1a納期変更のご連絡\n\n納期を変更します。\n", source="email")
    (chunk,) = chunk_document(doc)
    assert chunk.section == "納期変更のご連絡"


def test_email_without_header_falls_back_to_paragraphs():
    doc = make_doc("お疲れさまです。\n\n明日の会議は中止です。\n", source="email")
    (chunk,) = chunk_document(doc)
    assert chunk.section == ""
    assert chunk.text == "お疲れさまです。\n\n明日の会議は中止です。"


# --------------------------------------------------------------------------- chat


def test_chat_groups_whole_messages_with_channel_and_time_range():
    doc = load_doc("CHT-20261119-01")
    chunks = chunk_document(doc)
    messages = [line for line in doc.body.splitlines() if line.strip()]
    assert [line for c in chunks for line in c.text.splitlines()] == messages  # no message is split
    assert all(len(c.text.splitlines()) >= 2 for c in chunks)  # exchanges, not single lines
    assert chunks[0].section.startswith("#kaku-shoji-gpu 10:32-")
    assert chunks[-1].section.endswith("-11:05")
    assert all("#kaku-shoji-gpu" in c.embed_text.splitlines()[0] for c in chunks)


def test_short_chat_is_one_chunk():
    body = "[2026-11-19 10:32] 田中 美咲: お疲れさまです。\n[2026-11-19 10:34] 高橋 直樹: お疲れさまです。\n"
    (chunk,) = chunk_document(make_doc(body, source="chat", extra={"channel": "#general"}))
    assert chunk.section == "#general 10:32-10:34"


def test_chat_multiline_messages_are_not_split():
    message = "[2026-11-19 {:02d}:00] 田中 美咲: 一行目です。\n続きの行です。" + "あ" * 80 + "\n\n最後の行です。"
    body = "\n".join(message.format(hour) for hour in range(8, 20)) + "\n"
    doc = make_doc(body, source="chat")
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("[2026-11-19")
        assert chunk.text.endswith("最後の行です。")
    assert chunks[0].section.startswith("08:00-")  # no channel: time range only


def test_very_long_chat_message_is_split_at_sentence_ends_and_keeps_speaker():
    body = (
        "[2026-11-19 10:32] 田中 美咲: 了解です。\n"
        "[2026-11-19 10:40] 高橋 直樹: " + SENTENCE * 40 + "\n"
        "[2026-11-19 10:55] 田中 美咲: ありがとうございます。\n"
    )
    doc = make_doc(body, source="chat", extra={"channel": "#kaku-shoji-gpu"})
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.text.endswith("。")
        if SENTENCE in chunk.text:
            assert "[2026-11-19 10:40] 高橋 直樹:" in chunk.embed_text


@pytest.mark.parametrize(
    "lines",
    [
        ["10:32 田中: 電源の件です。", "10:34 高橋: 了解です。"],
        ["**田中 美咲** 10:32", "電源の件です。", "**高橋 直樹** 10:34", "了解です。"],
        ["田中: 電源の件です。", "高橋: 了解です。"],  # no timestamps at all
        ["[10:32] 田中 美咲\uff1a電源の件です。", "[10:34] 高橋 直樹\uff1a了解です。"],  # full-width colon
        ["ただの文章です。", "チャットの形をしていません。"],
    ],
)
def test_chat_in_unfamiliar_formats_still_chunks(lines):
    doc = make_doc("\n".join(lines * 20) + "\n", source="chat")
    chunks = chunk_document(doc, target_chars=120, max_chars=160)
    check_invariants(doc, chunks, 160)
    assert len(chunks) > 1
    assert all(c.text.endswith("。") for c in chunks)


# --------------------------------------------------------------------------- edge cases


@pytest.mark.parametrize("body", ["", "   ", "\n\n \t\n", "\u3000\n"])
@pytest.mark.parametrize("source", ["email", "document", "chat", "minutes", "unknown"])
def test_empty_or_whitespace_body_returns_no_chunks(body, source):
    assert chunk_document(make_doc(body, source=source)) == []


@pytest.mark.parametrize("source", ["email", "document", "chat", "minutes", "unknown"])
def test_giant_paragraph_without_punctuation(source):
    doc = make_doc("あ" * 2300, source=source)
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert sum(len(c.text) for c in chunks) == 2300
    assert all(len(c.text) >= 300 for c in chunks), "hard cuts should be even, no tiny tail"


def test_no_headings_at_all_uses_paragraph_splitting():
    paragraphs = [f"第{i}段落。" + SENTENCE * 3 for i in range(10)]
    doc = make_doc("\n\n".join(paragraphs) + "\n", source="unknown")
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert len(chunks) > 2
    assert all(c.section == "" for c in chunks)
    assert all(c.text.startswith("第") and c.text.endswith("。") for c in chunks)  # paragraph boundaries
    assert all(c.embed_text == f"架空商事 GPUサーバ導入案件\n{c.text}" for c in chunks)


def test_body_made_only_of_a_table():
    body = "| 担当 | 内容 |\n|---|---|\n| 佐藤 | 見積もり |\n| 田中 | 確認 |\n"
    doc = make_doc(body)
    (chunk,) = chunk_document(doc)
    assert chunk.text == body.strip()
    assert chunk.section == ""


def test_trailing_bare_heading_is_still_covered():
    doc = make_doc("## 概要\n\n本文です。\n\n## 付録\n")
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    assert chunks[-1].text.endswith("## 付録")


def test_crlf_line_endings():
    doc = load_doc("MIN-20261110-01")
    crlf = make_doc(doc.body.replace("\n", "\r\n"), source="minutes", title=doc.title)
    chunks = chunk_document(crlf)
    check_invariants(crlf, chunks)
    assert [c.section for c in chunks] == [c.section for c in chunk_document(doc)]


# --------------------------------------------------------------------------- embed_text


def test_embed_text_is_header_line_plus_text():
    chunks = chunk_document(load_doc("SPC-20261105-01"))
    chunk = chunk_with(chunks, "単相200V 30A")
    header = "架空商事 GPUサーバ導入案件 | GPUサーバ導入 技術仕様書 v1.2 | 3. 設置要件 > 3.2 電源"
    assert chunk.embed_text == f"{header}\n{chunk.text}"


def test_embed_header_drops_parts_already_in_the_title():
    chunks = chunk_document(load_doc("MIN-20261110-01"))
    chunk = chunk_with(chunks, "納期は2027年2月15日とする。")
    # the title already contains the project name
    assert chunk.embed_text.splitlines()[0] == "架空商事 GPUサーバ導入案件 第3回定例会議 議事録 | 3. 決定事項"


def test_embed_header_omits_id_only_title():
    (chunk,) = chunk_document(make_doc("本文です。"))
    assert chunk.embed_text == "架空商事 GPUサーバ導入案件\n本文です。"
    (chunk,) = chunk_document(make_doc("本文です。", project=""))
    assert chunk.embed_text == "本文です。"


def test_embed_header_stays_compact_for_long_titles_and_deep_paths():
    body = "# 題\n\n## " + "長い見出し" * 12 + "\n\n### " + "深い見出し" * 6 + "\n\n" + SENTENCE * 30 + "\n"
    doc = make_doc(body, title="とても長い文書タイトル" * 10)
    chunks = chunk_document(doc)
    check_invariants(doc, chunks)
    for chunk in chunks:
        header = chunk.embed_text[: -len(chunk.text)]
        assert len(header) <= 81
        assert header.strip() == "深い見出し" * 6  # the most specific context survives


# --------------------------------------------------------------------------- unfamiliar shapes

SHAPES = [
    "# 見出し\n", "## 2. 節\n", "### 2.1 小節\n", "【決定事項】\n", "■ 次回\n", "**強調**\n",
    "\n", "\n\n\n", "   \n", "\r\n", "\t", " ",
    "これは文です。", "短い。", "質問ですか?", "English sentence. Another One! ", "あ" * 700, "x" * 90 + "\n",
    "- 項目A\n", "- 項目B\n  続き\n", "1. 番号\n", "・中黒\n",
    "| a | b |\n", "|---|---|\n", "| 値 | 値2 |\n", "| " + "長" * 600 + " |\n",
    "```\n", "# in code\n", "---\n", "> 引用\n", "「かっこ。」", "終わり!!」",
    "From: a <a@x.example>\n", "Subject: 件名です\n",
    "[2026-11-19 10:32] 田中 美咲: こんにちは。\n", "10:40 高橋: " + "長文。" * 300 + "\n", "田中: はい\n",
]  # fmt: skip


@pytest.mark.parametrize("source", ["email", "document", "chat", "minutes", "unknown"])
def test_random_shapes_never_break_the_invariants(source):
    import random

    rng = random.Random(20261201)
    for _ in range(150):
        body = "".join(rng.choice(SHAPES) for _ in range(rng.randint(1, 30)))
        target, max_chars = rng.choice([(400, 500), (30, 50), (200, 250), (5, 3)])
        doc = make_doc(
            body,
            source=source,
            title=rng.choice(["DOC-1", "題名", "長い題" * 40]),
            extra=rng.choice([{}, {"channel": "#ch"}, {"channel": None}]),
        )
        chunks = chunk_document(doc, target_chars=target, max_chars=max_chars)
        check_invariants(doc, chunks, max_chars)
        assert bool(chunks) == bool(body.strip())
