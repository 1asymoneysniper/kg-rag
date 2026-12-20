import json

from .sections import build_parents, retrieve


def snapshot(*texts, doc="a"):
    chunks = {}
    for n, text in enumerate(texts, 1):
        cid = f"{doc}-{n}"
        source = dict(document_id=doc, chunk_id=cid, record_key=cid, paragraph_1_based=n)
        chunks[cid] = dict(text=text, source=json.dumps(source))
    return chunks


def test_section_body_beats_toc_and_unrelated_dense_hits():
    chunks = snapshot(
        "HYPERLINK _Toc123 4.4 分馏原理 PAGEREF _Toc123",
        "4.4 分馏原理",
        "装置产品包括石脑油。",
        "利用沸点差异分离组分。",
        "轻组分逐渐提浓。",
        "4.5 脱硫原理",
        "脱除硫化氢。",
    )
    parents = build_parents(chunks)
    for q in ("介绍分馏原理", "请介绍一下分馏的原理", "分馏原理是什么？"):
        hits = retrieve(q, chunks, parents, {"a-1": 1, "a-7": 0.98})
        assert [h["source"]["paragraph_1_based"] for h in hits] == [3, 4, 5]
        assert len({h["source"]["parent_id"] for h in hits}) == 1
        assert all(h["text"] == chunks[h["source"]["chunk_id"]]["text"] for h in hits)


def test_expand_only_same_document_and_section():
    chunks = snapshot("装置概述", "前一段。", "此处含关键字。", "后一段。", "其他说明", "无关内容。")
    chunks.update(snapshot("另一份文档。", doc="b"))
    hits = retrieve("关键字", chunks, build_parents(chunks), {"a-3": 0.9})
    assert [h["source"]["chunk_id"] for h in hits] == ["a-2", "a-3", "a-4"]


def test_rows_and_numbers_are_preserved():
    chunks = snapshot("14.5", "1.25/12.5", "相邻行")
    for i in (2, 3):
        chunk = chunks[f"a-{i}"]
        chunk["source"] = json.dumps(dict(json.loads(chunk["source"]), row_1_based=i))
    parents = build_parents(chunks)
    assert [p["children"] for p in parents] == [["a-1"], ["a-2"], ["a-3"]]
    assert [r["text"] for r in retrieve("查询", chunks, parents, {"a-2": 1})] == ["1.25/12.5"]


def test_markdown_body_in_same_record_and_bounded_parent():
    chunks = snapshot("## 精馏原理\n混合物按挥发度分离。", *(["内容。"] * 20))
    parents = build_parents(chunks)
    assert len(parents) == 2
    hits = retrieve("介绍精馏原理", chunks, parents, {})
    assert "挥发度" in hits[0]["text"]
    assert len(hits) == 8


def test_rerank_promotes_exact_tag_over_dense_distractors():
    chunks = snapshot(*[f"V-{n} 的参数在表中。" for n in range(201, 212)])
    for key, chunk in chunks.items():
        chunk["source"] = json.dumps(dict(json.loads(chunk["source"]), row_1_based=key))
    hits = retrieve("V-211 的参数", chunks, build_parents(chunks), {f"a-{n}": 1 / n for n in range(1, 10)})
    assert hits[0]["text"].startswith("V-211")
