from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.api import online as api
from . import online
from .documents import RagError, load_document


import numpy as np
from .documents import DocumentRecord


class TestEmbedding:
    __test__ = False
    identity = {"model": "test", "version": "1", "dimension": 3, "normalized": True}

    @staticmethod
    def encode_query(text):
        words = ("液位", "压力", "温度")
        vector = np.array([1 if word in text else 0.1 for word in words], dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def encode_documents(self, texts):
        return np.stack([self.encode_query(text) for text in texts])


def record(text, *, line=1, doc="original", ref=None, original=True, cells=(), anchor=None):
    return DocumentRecord(doc, doc + ".docx", "hazop_report", {"paragraph_1_based": line}, text, "f" * 64,
                          record_id=ref if not original else None, source_refs=(ref,) if original and ref else (),
                          source_sentences=((ref, 0),) if original and ref else (),
                          source_anchors=((ref, (0, tuple(anchor or text))),) if original and ref else (),
                          source_kind="original" if original else "dataset", cells=cells)


def test_html_supports_headings_and_tables_and_skips_script(tmp_path):
    path = Path(tmp_path) / "sample.html"
    path.write_text("<h1>流程说明</h1><script>删除内容</script><p>系统处于测试状态</p>"
                    "<table><tr><th>项目</th><th>设定值</th></tr>"
                    "<tr><td>压力</td><td>47</td></tr></table>", encoding="utf-8")
    records = load_document(path, "sample", "online_document", html_loader=online.html_records)
    assert all("删除内容" not in record.text for record in records)
    assert records[-1].columns == ("项目", "设定值")
    assert records[-1].locator["basis"] == "html"
    assert records[-1].headings == ((1, "流程说明"),)


def test_html_keeps_container_qualifiers_in_order():
    info = dict(document_id="demo", document_name="sample.html", document_type="online_document", sha256="f" * 64)
    records = list(online.html_records(
        "<section>只在停运时：<p>允许示范测试。</p><p>填写结果。</p></section>".encode(), info))
    assert records[0].text == "只在停运时：\n允许示范测试。"
    assert records[1].locator["context_incomplete"] is True


def test_upload_rejects_oversized_content_length_before_parsing(monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        response = client.post(f"/api/online/{uuid4()}/uploads/{uuid4()}",
                               headers={"content-length": str(api.MAX_BATCH_BYTES * 2)}, content=b"ignored")
    assert response.status_code == 413


def test_online_can_compare_equipment_in_distinct_fragments():
    from .documents import chunk_records
    from .retriever import Filters, RagService
    from .vector_store import VectorStore

    records = [record("V503 的上限为 47。"), record("V504 的上限为 32。", line=2), record("无关片段", line=3)]
    embedder = TestEmbedding()
    service = RagService(VectorStore.build(list(chunk_records(records)), embedder), embedder)
    query = "V503 和 V504 的测试上限分别是多少？"
    hits = service.retrieve(query, method="dense", filters=Filters(match_any_query_equipment=True))
    assert {hit["text"] for hit in hits} == {record.text for record in records[:2]}
    assert not service.retrieve(query, method="dense")


def test_html_keeps_trailing_container_qualifier():
    info = dict(document_id="demo", document_name="sample.html", document_type="online_document", sha256="f" * 64)
    record, = online.html_records("<section><p>允许示范测试。</p>但仅限停运时。</section>".encode(), info)
    assert record.text == "允许示范测试。\n但仅限停运时。"


def test_online_stream_delivers_progress_before_the_answer(monkeypatch, tmp_path):
    import asyncio
    import json
    from threading import Event

    unblock = Event()
    session, batch = uuid4(), uuid4()
    data = api.Question(question="测试流式问答", knowledge_base_id=api.catalog.DEFAULT, document_ids=[batch])

    def answer(session_id, request, progress, access):
        question = request.question
        collections = request.document_ids
        assert question == data.question
        assert session_id == session and collections == [batch]
        progress("retrieving")
        assert unblock.wait(2)
        progress("generating")
        return {"answer": "第一段。\n\n第二段。[1]", "evidence": [{"source_file": "sample.txt"}]}

    async def run():
        monkeypatch.setattr(api, "execute", answer)
        monkeypatch.setattr(api, "validate", lambda *args: None)
        monkeypatch.setattr(api.session_store, "BASE", tmp_path)
        api.session_store.batch_path(session, batch).mkdir(parents=True)
        request = api.Request({"type":"http"})
        request.state.access = api.Access("demo", True)
        response = await api.ask_stream(session, data, request)
        chunks = response.body_iterator
        try:
            event = json.loads(await asyncio.wait_for(anext(chunks), 2))
            assert event == {"type": "progress", "stage": "retrieving"}
            unblock.set()
            events = [json.loads(chunk) async for chunk in chunks]
            assert [event["type"] for event in events] == ["progress", "answer_text", "answer_text", "answer"]
            assert events[-1]["evidence"] == [{"source_file": "sample.txt"}]
            assert "\n".join(event["text"] for event in events if event["type"] == "answer_text") == events[-1]["answer"]
        finally:
            unblock.set()
            await chunks.aclose()

    asyncio.run(run())
