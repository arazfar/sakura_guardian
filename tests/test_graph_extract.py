import json
import random
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from kb.graph_extract import OUR_ORG, build_graph, build_people_directory, directory_for_role
from kb.metadata import load_corpus
from kb.models import Chunk, Document
from sakura_guardian.config import DEMO_CORPUS_ROOT

CORPUS = DEMO_CORPUS_ROOT / "acme"
GPU_PROJECT = "架空商事 GPUサーバ導入案件"

# One chunk per blank-line-separated paragraph (the real chunker is built elsewhere).
_PARAGRAPH_RE = re.compile(r"\S(?:.|\n(?!\s*\n))*")


def paragraph_chunks(doc: Document) -> list[Chunk]:
    chunks = []
    for seq, match in enumerate(_PARAGRAPH_RE.finditer(doc.body)):
        text = match.group(0)
        assert doc.body[match.start() : match.end()] == text
        chunks.append(
            Chunk(
                chunk_id=f"{doc.id}#{seq:03d}",
                doc_id=doc.id,
                seq=seq,
                text=text,
                char_start=match.start(),
                char_end=match.end(),
                section="",
                embed_text=text,
            )
        )
    return chunks


def make_doc(doc_id: str, body: str = "", **overrides) -> Document:
    fields = {
        "id": doc_id,
        "source": "document",
        "doc_type": "memo",
        "date": "2026-11-10",
        "author": "佐藤 健",
        "author_role": "営業",
        "project": "テスト案件",
        "access": "all",
        "title": doc_id,
        "body": body,
        "path": f"documents/{doc_id}.md",
        "extra": {},
    }
    return Document(**{**fields, **overrides})


class Graph:
    def __init__(self, docs, chunks=None):
        self.docs = list(docs)
        self.chunks = [c for d in self.docs for c in paragraph_chunks(d)] if chunks is None else list(chunks)
        self.nodes, self.edges = build_graph(self.docs, self.chunks)
        self.by_id = {node.id: node for node in self.nodes}

    def labelled(self, label):
        return [node for node in self.nodes if node.label == label]

    def pairs(self, edge_type):
        return {(edge.src, edge.dst) for edge in self.edges if edge.type == edge_type}

    def person(self, name):
        matches = [node for node in self.labelled("Person") if node.props["name"] == name]
        assert len(matches) == 1, f"expected exactly one person named {name}, got {len(matches)}"
        return matches[0]

    def mentioned_in(self, needle):
        """Names of people with a MENTIONS edge from the (single) chunk containing ``needle``."""
        chunk_ids = [f"chunk:{c.chunk_id}" for c in self.chunks if needle in c.text]
        assert len(chunk_ids) == 1, f"{needle!r} is in {len(chunk_ids)} chunks"
        return {self.by_id[dst].props["name"] for src, dst in self.pairs("MENTIONS") if src == chunk_ids[0]}


@pytest.fixture(scope="module")
def graph():
    return Graph(load_corpus(CORPUS))


# -- shape and integrity -----------------------------------------------------


def test_node_counts(graph):
    counts = Counter(node.label for node in graph.nodes)
    assert counts["Document"] == 6
    assert counts["Chunk"] == len(graph.chunks) > 6
    assert counts["Person"] == 6
    assert counts["Project"] == 2


def test_node_ids_are_unique_and_prefixed(graph):
    ids = [node.id for node in graph.nodes]
    assert len(ids) == len(set(ids))
    prefixes = {
        "Document": "doc:",
        "Chunk": "chunk:",
        "Person": "person:",
        "Project": "project:",
        "Decision": "decision:",
        "ActionItem": "action:",
    }
    for node in graph.nodes:
        assert node.id.startswith(prefixes[node.label])
    assert "doc:MIN-20261110-01" in graph.by_id
    assert "chunk:MIN-20261110-01#000" in graph.by_id


def test_edges_are_unique_and_connect_existing_nodes(graph):
    keys = [(edge.src, edge.dst, edge.type) for edge in graph.edges]
    assert len(keys) == len(set(keys))
    for edge in graph.edges:
        assert edge.src in graph.by_id and edge.dst in graph.by_id, edge


def test_edge_endpoint_labels_follow_the_schema(graph):
    schema = {
        "HAS_CHUNK": ("Document", "Chunk"),
        "NEXT": ("Chunk", "Chunk"),
        "AUTHORED": ("Person", "Document"),
        "PART_OF": ("Document", "Project"),
        "SENT_TO": ("Document", "Person"),
        "ATTENDED": ("Person", "Document"),
        "POSTED_IN": ("Person", "Document"),
        "MENTIONS": ("Chunk", "Person"),
        "REFERENCES": ("Document", "Document"),
        "DECIDED": ("Document", "Decision"),
        "HAS_ACTION": ("Document", "ActionItem"),
        "ASSIGNED_TO": ("ActionItem", "Person"),
    }
    for edge in graph.edges:
        labels = (graph.by_id[edge.src].label, graph.by_id[edge.dst].label)
        if edge.type == "IN_CHUNK":
            assert labels[0] in ("Decision", "ActionItem") and labels[1] == "Chunk"
        else:
            assert labels == schema[edge.type], edge


def test_output_is_deterministic_and_independent_of_input_order(graph):
    docs, chunks = list(graph.docs), list(graph.chunks)
    rng = random.Random(7)
    rng.shuffle(docs)
    rng.shuffle(chunks)
    nodes, edges = build_graph(docs, chunks)
    assert nodes == graph.nodes
    assert edges == graph.edges


def test_graph_is_json_serialisable(graph):
    json.dumps([asdict(node) for node in graph.nodes] + [asdict(edge) for edge in graph.edges], ensure_ascii=False)


# -- documents, chunks, projects ---------------------------------------------


def test_document_nodes_carry_metadata_but_not_the_body(graph):
    spec = graph.by_id["doc:SPC-20261105-01"].props
    assert spec == {
        "id": "SPC-20261105-01",
        "title": "GPUサーバ導入 技術仕様書 v1.2",
        "date": "2026-11-05",
        "source": "document",
        "doc_type": "spec",
        "access": "all",
        "project": GPU_PROJECT,
        "author": "田中 美咲",
        "author_role": "技術",
        "path": "documents/SPC-20261105-01.md",
        "version": "1.2",
    }
    assert graph.by_id["doc:CHT-20261119-01"].props["channel"] == "#kaku-shoji-gpu"


def test_every_chunk_node_carries_its_documents_access_and_metadata(graph):
    docs = {doc.id: doc for doc in graph.docs}
    chunk_nodes = graph.labelled("Chunk")
    assert len(chunk_nodes) == len(graph.chunks)
    for node in chunk_nodes:
        doc = docs[node.props["doc_id"]]
        for key in ("access", "date", "source", "doc_type", "project", "title", "author"):
            assert node.props[key] == getattr(doc, key)
        assert doc.body[node.props["char_start"] : node.props["char_end"]] == node.props["text"]
        assert node.id == f"chunk:{node.props['doc_id']}#{node.props['seq']:03d}"
    memo_access = {n.props["access"] for n in chunk_nodes if n.props["doc_id"] == "MEM-20261120-01"}
    assert memo_access == {"manager"}
    assert {n.props["access"] for n in chunk_nodes if n.props["doc_id"] != "MEM-20261120-01"} == {"all"}


def test_has_chunk_and_next_edges(graph):
    assert graph.pairs("HAS_CHUNK") == {(f"doc:{c.doc_id}", f"chunk:{c.chunk_id}") for c in graph.chunks}
    expected_next = set()
    for doc in graph.docs:
        ordered = sorted((c for c in graph.chunks if c.doc_id == doc.id), key=lambda c: c.seq)
        expected_next |= {(f"chunk:{a.chunk_id}", f"chunk:{b.chunk_id}") for a, b in zip(ordered, ordered[1:])}
    assert graph.pairs("NEXT") == expected_next
    assert len(expected_next) == len(graph.chunks) - len(graph.docs)


def test_two_projects_and_part_of_edges(graph):
    projects = {node.props["name"]: node.id for node in graph.labelled("Project")}
    assert set(projects) == {GPU_PROJECT, "社内ポータル刷新"}
    part_of = graph.pairs("PART_OF")
    assert len(part_of) == 6
    assert ("doc:EML-20261112-02", projects["社内ポータル刷新"]) in part_of
    assert ("doc:MEM-20261120-01", projects[GPU_PROJECT]) in part_of


def test_project_spelling_variants_are_one_project():
    g = Graph([make_doc("A-1", project="架空商事 GPUサーバ導入案件"), make_doc("A-2", project="架空商事　GPUサーバ導入案件 ")])
    assert len(g.labelled("Project")) == 1


# -- people ------------------------------------------------------------------


def test_expected_people_exist_with_roles_and_orgs(graph):
    assert {node.props["name"] for node in graph.labelled("Person")} == {
        "佐藤 健",
        "田中 美咲",
        "鈴木 一郎",
        "高橋 直樹",
        "山本 部長",
        "小林",
    }
    for name, role in [("佐藤 健", "営業"), ("田中 美咲", "技術"), ("鈴木 一郎", "管理職"), ("高橋 直樹", "技術")]:
        props = graph.person(name).props
        assert props["role"] == role
        assert props["org"] == OUR_ORG
    yamamoto = graph.person("山本 部長").props
    assert (yamamoto["org"], yamamoto["title"], yamamoto["dept"]) == ("架空商事", "部長", "情報システム部")
    assert yamamoto["email"] == "yamamoto@kaku-shoji.example"
    assert yamamoto["role"] is None
    kobayashi = graph.person("小林").props
    assert kobayashi["org"] == "架空商事"
    assert "小林 様" in kobayashi["aliases"]


def test_bare_surname_and_full_name_are_one_person(graph):
    sato = [node for node in graph.labelled("Person") if node.props["surname"] == "佐藤"]
    assert [node.id for node in sato] == ["person:佐藤_健"]
    assert "佐藤" in sato[0].props["aliases"]
    assert graph.mentioned_in("営業の佐藤です") == {"佐藤 健"}
    assert graph.mentioned_in("佐藤までご連絡ください") == {"佐藤 健"}


def test_title_spellings_are_one_person_with_aliases(graph):
    yamamoto = graph.person("山本 部長")
    assert yamamoto.id == "person:山本"
    assert {"山本", "山本部長"} <= set(yamamoto.props["aliases"])
    assert graph.mentioned_in("田中より、GPUサーバ4台構成") == {"田中 美咲", "山本 部長"}


def test_companies_and_groups_are_not_people(graph):
    names = " ".join(node.props["name"] for node in graph.labelled("Person"))
    for not_a_person in ("架空商事", "開発", "チーム", "設備", "情報システム"):
        assert not_a_person not in names


def test_authored_edges(graph):
    assert graph.pairs("AUTHORED") == {
        ("person:田中_美咲", "doc:CHT-20261119-01"),
        ("person:高橋_直樹", "doc:EML-20261112-02"),
        ("person:佐藤_健", "doc:EML-20261118-01"),
        ("person:鈴木_一郎", "doc:MEM-20261120-01"),
        ("person:佐藤_健", "doc:MIN-20261110-01"),
        ("person:田中_美咲", "doc:SPC-20261105-01"),
    }


def test_email_to_and_cc_edges(graph):
    sent = {(edge.src, edge.dst): edge.props for edge in graph.edges if edge.type == "SENT_TO"}
    assert sent == {
        ("doc:EML-20261118-01", "person:山本"): {"kind": "to"},
        ("doc:EML-20261118-01", "person:田中_美咲"): {"kind": "cc"},
        ("doc:EML-20261118-01", "person:鈴木_一郎"): {"kind": "cc"},
    }  # the other e-mail is addressed to 開発チーム, which is not a person


def test_minutes_attendees(graph):
    assert graph.pairs("ATTENDED") == {
        (person, "doc:MIN-20261110-01")
        for person in ("person:山本", "person:小林", "person:佐藤_健", "person:田中_美咲", "person:鈴木_一郎")
    }


def test_chat_speakers(graph):
    assert graph.pairs("POSTED_IN") == {
        (person, "doc:CHT-20261119-01")
        for person in ("person:田中_美咲", "person:高橋_直樹", "person:佐藤_健", "person:鈴木_一郎")
    }


def test_minutes_reference_the_spec(graph):
    assert graph.pairs("REFERENCES") == {("doc:MIN-20261110-01", "doc:SPC-20261105-01")}


def test_fixture_mentions(graph):
    assert graph.mentioned_in("鈴木の決裁で検討する") == {"鈴木 一郎"}
    assert graph.mentioned_in("お疲れさまです。高橋です。") == {"高橋 直樹"}
    assert graph.mentioned_in("出席者:") == {"山本 部長", "小林", "佐藤 健", "田中 美咲", "鈴木 一郎"}
    # the spec names the customer company many times but no person
    spec_chunks = {f"chunk:{c.chunk_id}" for c in graph.chunks if c.doc_id == "SPC-20261105-01"}
    assert not {src for src, _ in graph.pairs("MENTIONS")} & spec_chunks


# -- person resolution: precision over recall --------------------------------


def people_mentioned(docs, text):
    """Names with a MENTIONS edge from a one-chunk document whose body is ``text``."""
    probe = make_doc("ZZ-PROBE", body=text, author="総務部", author_role="総務")
    g = Graph([*docs, probe])
    return {g.by_id[dst].props["name"] for src, dst in g.pairs("MENTIONS") if src.startswith("chunk:ZZ-PROBE")}


def test_shared_surname_resolves_to_nobody():
    docs = [make_doc("A-1", author="佐藤 健"), make_doc("A-2", author="佐藤 花子", author_role="技術")]
    assert people_mentioned(docs, "佐藤さんに確認する。佐藤より連絡。") == set()
    assert people_mentioned(docs, "佐藤 健さんに確認する。") == {"佐藤 健"}
    assert people_mentioned(docs, "佐藤花子より連絡。") == {"佐藤 花子"}
    g = Graph(docs)
    assert all("佐藤" not in node.props["aliases"] for node in g.labelled("Person"))


def test_shared_surname_in_structured_fields_makes_no_edge():
    body = "- 出席者: 佐藤(営業)、佐藤 花子(技術)\n"
    docs = [make_doc("A-1", author="佐藤 健"), make_doc("M-1", body=body, author="佐藤 花子", author_role="技術")]
    g = Graph(docs)
    assert g.pairs("ATTENDED") == {("person:佐藤_花子", "doc:M-1")}
    assert len(g.labelled("Person")) == 2


@pytest.mark.parametrize(
    "text",
    [
        "小林さんに確認する。",  # 林 inside 小林
        "森林の保全について。",  # 林 inside a common word
        "林業の話。",
        "林の中を歩く。",  # a one-character surname never matches bare
        "若林様、小林 様",
    ],
)
def test_surname_inside_another_word_is_not_a_mention(text):
    docs = [make_doc("A-1", author="林 太郎")]
    assert people_mentioned(docs, text) == set()


@pytest.mark.parametrize("text", ["林さんに確認する。", "担当は林 太郎です。", "林部長より説明。", "林太郎(営業)"])
def test_one_character_surname_matches_with_a_person_marker(text):
    assert people_mentioned([make_doc("A-1", author="林 太郎")], text) == {"林 太郎"}


@pytest.mark.parametrize(
    "text",
    [
        "佐藤 一郎さんが来社。",  # a different given name: somebody else
        "佐藤健太さんが来社。",  # the given name runs on
        "佐藤商店に発注。",
        "加佐藤という地名。",
        "佐藤工業の見積もり。",
    ],
)
def test_other_people_and_words_sharing_a_surname_are_not_mentions(text):
    assert people_mentioned([make_doc("A-1", author="佐藤 健")], text) == set()


@pytest.mark.parametrize(
    "text",
    [
        "弊社佐藤より連絡します。",
        "佐藤さん、ありがとうございます。",
        "| 佐藤 | 見積もり提出 | 11/17 |",
        "営業の佐藤です。",
        "(佐藤)",
        "佐藤　健（営業）",  # full-width space and parentheses
        "佐藤健様",
        "佐藤",
    ],
)
def test_bare_and_decorated_surnames_are_mentions(text):
    assert people_mentioned([make_doc("A-1", author="佐藤 健")], text) == {"佐藤 健"}


def test_same_surname_on_different_sides_is_not_merged():
    minutes = "- 出席者: 山本 部長(架空商事 情報システム部)、山本 太郎(技術)\n\n山本より説明があった。\n"
    g = Graph([make_doc("M-1", body=minutes, source="minutes", doc_type="minutes")])
    people = {node.props["name"]: node.props for node in g.labelled("Person")}
    assert "山本 太郎" in people
    assert people["山本 太郎"]["org"] == OUR_ORG
    assert "山本 部長" not in people["山本 太郎"]["aliases"]
    assert g.pairs("ATTENDED") == {("person:山本_太郎", "doc:M-1")}  # 山本 部長 is dropped, not merged
    assert g.mentioned_in("山本より説明") == set()


def test_surname_only_people_with_conflicting_orgs_are_dropped():
    body = "- 出席者: 森田 部長(架空商事 情報システム部)、森田 様(別会社 営業部)\n"
    g = Graph([make_doc("M-1", body=body)])
    assert [n.props["name"] for n in g.labelled("Person")] == ["佐藤 健"]  # only the author


def test_email_address_identifies_a_person():
    body = "From: 佐藤 健 <sato@vendor.example>\nTo: 佐藤 <hanako@vendor.example>\nSubject: 件\n\n本文\n"
    docs = [
        make_doc("E-1", body=body),
        make_doc("E-2", body="From: 佐藤 花子 <hanako@vendor.example>\n\n本文\n", author="佐藤 花子"),
    ]
    g = Graph(docs)
    assert ("doc:E-1", "person:佐藤_花子") in g.pairs("SENT_TO")


def test_unsplit_full_name_matches_the_spaced_one():
    body = "[10:00] 佐藤健: おはようございます\n[10:01] 田中: はい\n"
    g = Graph([make_doc("C-1", body=body, source="chat", doc_type="chat")])
    assert g.pairs("POSTED_IN") == {("person:佐藤_健", "doc:C-1")}  # 田中 is nobody we know


def test_glued_title_is_read_with_the_known_surname():
    body = "- 出席者: 田中本部長、山本部長\n"
    docs = [make_doc("A-1", author="田中 美咲", author_role="技術"), make_doc("M-1", body=body)]
    g = Graph(docs)
    assert ("person:田中_美咲", "doc:M-1") in g.pairs("ATTENDED")
    assert g.person("山本 部長").id == "person:山本"
    assert all(node.props["surname"] not in ("田中本", "山") for node in g.labelled("Person"))


def test_company_and_department_written_before_the_name():
    body = "To: 架空商事 情報システム部 山本部長 <y@kaku-shoji.example>\nCc: 営業部 佐藤、長谷部 誠\n\n本文\n"
    g = Graph([make_doc("E-1", body=body)])
    yamamoto = g.person("山本 部長").props
    assert (yamamoto["org"], yamamoto["dept"]) == ("架空商事", "情報システム部")
    assert {n.props["name"] for n in g.labelled("Person")} == {"佐藤 健", "山本 部長", "長谷部 誠"}
    assert {(e.dst, e.props["kind"]) for e in g.edges if e.type == "SENT_TO"} == {
        ("person:山本", "to"),
        ("person:佐藤_健", "cc"),
        ("person:長谷部_誠", "cc"),
    }


def test_author_that_is_not_a_person_makes_no_person():
    g = Graph([make_doc("A-1", author="総務部", author_role="総務"), make_doc("A-2", author="架空商事株式会社")])
    assert g.labelled("Person") == []
    assert g.pairs("AUTHORED") == set()


def test_front_matter_recipients_and_attendees_are_used_when_given():
    doc = make_doc(
        "E-1",
        body="本文のみ。\n",
        extra={"to": ["山本 部長"], "cc": "田中 美咲, 鈴木 一郎", "attendees": ["小林 様(架空商事 情報システム部)"]},
    )
    g = Graph([doc])
    sent = {(edge.dst, edge.props["kind"]) for edge in g.edges if edge.type == "SENT_TO"}
    assert sent == {("person:山本", "to"), ("person:田中_美咲", "cc"), ("person:鈴木_一郎", "cc")}
    assert g.pairs("ATTENDED") == {("person:小林", "doc:E-1")}


def test_to_wins_over_cc_for_the_same_person():
    body = "To: 田中 美咲 <t@vendor.example>\nCc: 田中 美咲 <t@vendor.example>\n\n本文\n"
    g = Graph([make_doc("E-1", body=body)])
    assert [edge.props for edge in g.edges if edge.type == "SENT_TO"] == [{"kind": "to"}]


def test_attendee_list_as_bullets_under_a_heading():
    body = "# 定例\n\n## 出席者\n\n- 架空商事: 山本部長、小林様\n- 当社: 佐藤 健、田中 美咲(技術)\n\n## 議題\n\n- 高橋 直樹\n"
    g = Graph([make_doc("M-1", body=body, source="minutes", doc_type="minutes")])
    assert g.pairs("ATTENDED") == {
        (person, "doc:M-1") for person in ("person:山本", "person:小林", "person:佐藤_健", "person:田中_美咲")
    }
    assert g.person("山本 部長").props["org"] == "架空商事"


def test_other_plausible_body_conventions():
    known = [
        make_doc("A-1", author="田中 美咲", author_role="技術"),
        make_doc("A-2", author="鈴木 一郎", author_role="管理職"),
        make_doc("A-3", author="高橋 直樹", author_role="技術"),
    ]
    minutes = make_doc(
        "M-1",
        body=(
            "# 第4回定例\n\n参加者：山本部長、小林様（架空商事）／佐藤・田中、鈴木（当社）\n\n"
            "■ 決定事項\n・納期は3/1とする\n\n"
            "■ 宿題\n・田中さん：電源工事の見積もり依頼（〆切 12/5）\n・山本部長：稟議の確認 12月10日まで\n"
        ),
        source="minutes",
        doc_type="minutes",
        date="2026-11-24",
    )
    email = make_doc(
        "E-1",
        body="差出人: 山本（架空商事）<yamamoto@kaku-shoji.example>\n宛先: 佐藤様\nCC: 田中様、鈴木様\n件名: Re: 納期\n\n本文\n",
        source="email",
        doc_type="email",
        author="山本 部長",
        author_role="顧客",
    )
    chat = make_doc(
        "C-1",
        body="田中 美咲  10:32\n回答きました\n**鈴木 一郎** (11:05): 保留で\n10:40 佐藤: はい\nbot: build passed\nURL: http://x.example\n",
        source="chat",
        doc_type="chat",
    )
    g = Graph([*known, minutes, email, chat])
    assert len(g.labelled("Person")) == 6  # the four of us, 山本 部長 and 小林; no "bot", no "URL"
    assert g.pairs("ATTENDED") == {
        (person, "doc:M-1")
        for person in ("person:山本", "person:小林", "person:佐藤_健", "person:田中_美咲", "person:鈴木_一郎")
    }
    assert g.person("小林").props["org"] == "架空商事"
    assert g.pairs("AUTHORED") >= {("person:山本", "doc:E-1")}
    assert {(e.dst, e.props["kind"]) for e in g.edges if e.type == "SENT_TO"} == {
        ("person:佐藤_健", "to"),
        ("person:田中_美咲", "cc"),
        ("person:鈴木_一郎", "cc"),
    }
    assert g.pairs("POSTED_IN") == {
        (person, "doc:C-1") for person in ("person:田中_美咲", "person:鈴木_一郎", "person:佐藤_健")
    }
    assert [n.props["text"] for n in g.labelled("Decision")] == ["納期は3/1とする"]
    actions = g.labelled("ActionItem")
    assert [(n.props["assignee"], n.props["due_date"]) for n in actions] == [
        ("田中さん", "2026-12-05"),
        ("山本部長", "2026-12-10"),
    ]
    assert g.pairs("ASSIGNED_TO") == {(actions[0].id, "person:田中_美咲"), (actions[1].id, "person:山本")}


def test_references_need_an_exact_id_and_ignore_self_citations():
    docs = [
        make_doc("SPC-1", body="本書 SPC-1 は SPC-10 とは別。XSPC-2 や SPC-2-draft は対象外。"),
        make_doc("SPC-10", body="関連: SPC-1、(SPC-2)"),
        make_doc("SPC-2", body="参照なし", extra={"supersedes": "SPC-1"}),
    ]
    g = Graph(docs)
    assert g.pairs("REFERENCES") == {
        ("doc:SPC-1", "doc:SPC-10"),
        ("doc:SPC-10", "doc:SPC-1"),
        ("doc:SPC-10", "doc:SPC-2"),
        ("doc:SPC-2", "doc:SPC-1"),
    }
    via = {(edge.src, edge.dst): edge.props["via"] for edge in g.edges if edge.type == "REFERENCES"}
    assert via[("doc:SPC-2", "doc:SPC-1")] == "front_matter"
    assert via[("doc:SPC-10", "doc:SPC-1")] == "body"


# -- tolerance ---------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "",
        "\n\n\n",
        "ただの文章。パターンは何もない。",
        "To:\nCc: ,,,\nFrom: <>\n\n- 出席者:\n- 参加者: 、、\n[] : \n: :\n|||\n| | |\n## 決定事項\n## アクションアイテム\n|---|\n",
        "出席者: 10名(詳細は別紙)、他3名、事務局\n[12:00] : 発言者なし\n",
        "## 宿題\n\n- \n- [ ] \n| 担当 |\n|---|\n| |\n",
    ],
)
def test_bodies_without_usable_patterns_do_not_crash_or_invent_people(body):
    for source in ("email", "document", "chat", "minutes"):
        g = Graph([make_doc("X-1", body=body, source=source, doc_type=source)])
        assert [n.props["name"] for n in g.labelled("Person")] == ["佐藤 健"]
        assert {edge.type for edge in g.edges} <= {"AUTHORED", "PART_OF", "HAS_CHUNK", "NEXT", "MENTIONS"}


def test_empty_inputs():
    assert build_graph([], []) == ([], [])
    assert build_people_directory([]) == []
    nodes, edges = build_graph([make_doc("A-1", body="本文")], [])
    assert {node.label for node in nodes} == {"Document", "Person", "Project"}


def test_chunk_of_an_unknown_document_is_rejected():
    doc = make_doc("A-1", body="本文")
    orphan = Chunk("B-9#000", "B-9", 0, "本文", 0, 2, "", "本文")
    with pytest.raises(ValueError, match="B-9"):
        build_graph([doc], [orphan])


def test_duplicate_ids_are_rejected():
    doc = make_doc("A-1", body="本文")
    chunk = Chunk("A-1#000", "A-1", 0, "本文", 0, 2, "", "本文")
    with pytest.raises(ValueError, match="duplicate document"):
        build_graph([doc, doc], [])
    with pytest.raises(ValueError, match="duplicate chunk"):
        build_graph([doc], [chunk, chunk])


# -- people directory ("who to ask") ------------------------------------------


@pytest.fixture(scope="module")
def directory():
    return build_people_directory(load_corpus(CORPUS))


def test_directory_has_one_entry_per_person(directory, graph):
    assert [entry["person_id"] for entry in directory] == [node.id for node in graph.labelled("Person")]
    entry = next(e for e in directory if e["name"] == "田中 美咲")
    assert (entry["role"], entry["org"]) == ("技術", OUR_ORG)
    assert entry["doc_ids"] == ["CHT-20261119-01", "EML-20261118-01", "MIN-20261110-01", "SPC-20261105-01"]
    assert {(t["doc_id"], t["relation"]) for t in entry["topics"]} == {
        ("SPC-20261105-01", "authored"),
        ("MIN-20261110-01", "attended"),
        ("EML-20261118-01", "cc"),
        ("CHT-20261119-01", "authored"),
        ("CHT-20261119-01", "posted"),
    }
    spec_topic = next(t for t in entry["topics"] if t["doc_id"] == "SPC-20261105-01")
    assert spec_topic == {
        "doc_id": "SPC-20261105-01",
        "relation": "authored",
        "project": GPU_PROJECT,
        "title": "GPUサーバ導入 技術仕様書 v1.2",
        "doc_type": "spec",
        "date": "2026-11-05",
        "access": "all",
    }
    json.dumps(directory, ensure_ascii=False)


def test_directory_is_built_from_restricted_documents_too_and_tags_them(directory):
    suzuki = next(e for e in directory if e["name"] == "鈴木 一郎")
    assert "MEM-20261120-01" in suzuki["doc_ids"]
    memo_topics = [t for t in suzuki["topics"] if t["doc_id"] == "MEM-20261120-01"]
    assert [(t["relation"], t["access"], t["doc_type"]) for t in memo_topics] == [("authored", "manager", "memo")]
    assert all(topic["access"] in ("all", "manager") for entry in directory for topic in entry["topics"])


@pytest.mark.parametrize("role", ["営業", "技術", "guest"])
def test_directory_for_role_hides_restricted_documents(directory, role):
    visible = directory_for_role(directory, role)
    assert "MEM-20261120-01" not in json.dumps(visible, ensure_ascii=False)
    assert "価格方針メモ" not in json.dumps(visible, ensure_ascii=False)
    suzuki = next(e for e in visible if e["name"] == "鈴木 一郎")
    assert suzuki["role"] == "管理職"  # still suggestible as the manager to ask
    if role == "guest":  # unknown role: no document is visible at all
        assert all(entry["topics"] == [] and entry["doc_ids"] == [] for entry in visible)
    else:
        assert "MIN-20261110-01" in suzuki["doc_ids"]


def test_directory_for_manager_keeps_restricted_documents(directory):
    visible = directory_for_role(directory, "管理職")
    assert visible == directory
    assert "MEM-20261120-01" in next(e for e in visible if e["name"] == "鈴木 一郎")["doc_ids"]


# -- decisions and action items (stretch) --------------------------------------


def test_minutes_decisions(graph):
    decisions = graph.labelled("Decision")
    assert [node.props["text"] for node in decisions] == [
        "納期は2027年2月15日とする。",
        "共有ストレージ容量を200TBに変更し、再見積もりを提出する。",
        "次回定例は11月24日(火) 14:00から開催する。",
    ]
    assert graph.pairs("DECIDED") == {("doc:MIN-20261110-01", node.id) for node in decisions}
    for node in decisions:
        assert (node.props["doc_id"], node.props["date"], node.props["access"]) == ("MIN-20261110-01", "2026-11-10", "all")


def test_minutes_action_items(graph):
    actions = graph.labelled("ActionItem")
    assert [(n.props["assignee"], n.props["task"], n.props["due"], n.props["due_date"]) for n in actions] == [
        ("佐藤", "ストレージ200TB構成の再見積もりを提出", "11/17", "2026-11-17"),
        ("田中", "電源・ラック要件の確認事項リストを送付", "11/13", "2026-11-13"),
        ("山本部長", "データセンターの電源容量を確認", "11/30", "2026-11-30"),
    ]
    assert graph.pairs("HAS_ACTION") == {("doc:MIN-20261110-01", node.id) for node in actions}
    assert graph.pairs("ASSIGNED_TO") == {
        (actions[0].id, "person:佐藤_健"),
        (actions[1].id, "person:田中_美咲"),
        (actions[2].id, "person:山本"),
    }
    assert all(node.props["access"] == "all" for node in actions)


def test_items_link_to_the_chunk_that_contains_them(graph):
    in_chunk = dict(graph.pairs("IN_CHUNK"))
    items = graph.labelled("Decision") + graph.labelled("ActionItem")
    assert set(in_chunk) == {node.id for node in items}
    for node in items:
        needle = node.props["task"] if node.label == "ActionItem" else node.props["text"]
        assert needle in graph.by_id[in_chunk[node.id]].props["text"]


def test_action_items_as_bullets_and_year_rollover():
    body = (
        "# 定例議事録\n\n## 決定事項\n\n1. 構成はA案とする\n\n"
        "## 宿題\n\n"
        "- 田中: 仕様書を更新する(期限: 12/20)\n"
        "- [ ] 保守条件を確認する(担当: 鈴木 一郎、期限: 1/15)\n"
        "- 佐藤、田中: 顧客へ日程を連絡 11/28まで\n"
        "- 担当未定の作業\n"
    )
    docs = [
        make_doc("M-1", body=body, source="minutes", doc_type="minutes", date="2026-11-25", access="manager"),
        make_doc("A-1", author="田中 美咲", author_role="技術"),
        make_doc("A-2", author="鈴木 一郎", author_role="管理職"),
    ]
    g = Graph(docs)
    assert [n.props["text"] for n in g.labelled("Decision")] == ["構成はA案とする"]
    actions = g.labelled("ActionItem")
    assert [(n.props["assignee"], n.props["due"], n.props["due_date"]) for n in actions] == [
        ("田中", "12/20", "2026-12-20"),
        ("鈴木 一郎", "1/15", "2027-01-15"),
        ("佐藤、田中", "11/28", "2026-11-28"),
        (None, None, None),
    ]
    assert actions[0].props["task"] == "仕様書を更新する(期限: 12/20)"
    assert g.pairs("ASSIGNED_TO") == {
        (actions[0].id, "person:田中_美咲"),
        (actions[1].id, "person:鈴木_一郎"),
        (actions[2].id, "person:佐藤_健"),
        (actions[2].id, "person:田中_美咲"),
    }
    assert {n.props["access"] for n in actions + g.labelled("Decision")} == {"manager"}


def test_overdue_item_without_a_year_stays_near_the_meeting_date():
    body = "# 議事録\n\n## ToDo\n\n| 担当 | 内容 | 期限 |\n|---|---|---|\n| 佐藤 | 持ち越し | 11/5 |\n| 佐藤 | 月末対応 | 11月末 |\n"
    g = Graph([make_doc("M-1", body=body, source="minutes", doc_type="minutes", date="2026-11-10")])
    assert [(n.props["due"], n.props["due_date"]) for n in g.labelled("ActionItem")] == [
        ("11/5", "2026-11-05"),
        ("11月末", None),
    ]


def test_no_decision_or_action_nodes_outside_minutes_or_without_the_headings():
    body = "## 決定事項\n\n- これは議事録ではない\n\n## ToDo\n\n- 何か\n"
    g = Graph([make_doc("D-1", body=body), make_doc("M-1", body="# 議事録\n\n- 箇条書きのみ\n", source="minutes")])
    assert g.labelled("Decision") == [] and g.labelled("ActionItem") == []


def test_a_title_containing_a_keyword_is_not_a_section():
    body = "# アクション管理システム 定例議事録\n\n- 出席者: 佐藤 健\n- 場所: 会議室\n\n## 議題\n\n- 進捗\n"
    g = Graph([make_doc("M-1", body=body, source="minutes", doc_type="minutes")])
    assert g.labelled("ActionItem") == []
