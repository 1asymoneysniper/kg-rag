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


def test_online_upload_build_status_and_session_scope(monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    stored = {}

    class Connection:
        def has_collection(self, collection, **kwargs):
            return collection in stored

        def close(self):
            pass

    def ingest(collection, paths, update):
        update("parsing")
        files = [(path.name, path.read_bytes()) for path in paths]
        update("indexing")
        stored[collection] = files

    def status(collection, connection):
        if collection not in stored:
            raise RagError("index_missing", "missing")

    def answer(question, collections):
        assert question == "设定值是多少？"
        if any(collection not in stored for collection in collections):
            raise RagError("index_missing", "missing")
        return {"answer": "测试值是 47。 [1]", "evidence": [{"source_file": stored[collections[0]][0][0]}]}

    monkeypatch.setattr(api, "connect", lambda *args: Connection())
    monkeypatch.setattr(online, "ingest", ingest)
    monkeypatch.setattr(online, "answer", answer)
    monkeypatch.setattr(api, "load_milvus_service", status)
    session = uuid4()
    batch = uuid4()
    path = f"/api/online/{session}/uploads/{batch}"
    data = {"question": "设定值是多少？", "batches": [str(batch)]}
    with TestClient(app) as client:
        response = client.post(path, files=[("files", ("sample.txt", "测试值是 47。".encode()))])
        assert response.status_code == 202
        assert stored[api.collection_name(session, batch)] == [("sample.txt", "测试值是 47。".encode())]
        assert client.get(path).json() == {"stage": "ready"}
        assert client.post(path, files=[("files", ("sample.txt", b"new"))]).status_code == 409
        response = client.post(f"/api/online/{session}/ask", json=data)
        assert response.json()["evidence"] == [{"source_file": "sample.txt"}]
        assert client.post(f"/api/online/{uuid4()}/ask", json=data).status_code == 409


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


def test_online_answer_keeps_negation_and_marks_truncation():
    passages = [
        {"text": "压力升高不会导致停机。", "source": {"source_kind": "original"}, "whole_record": True},
        {"text": "会导致停机。", "source": {"source_kind": "mineru_unverified"}, "whole_record": False},
    ]
    result = online.OnlineExtraction.model_validate({"findings": [
        {"assessment": "answer", "conclusion": "压力升高导致停机。", "citations": [1],
         "highlights": [{"citation": 1, "quote": "导致停机"}]},
        {"assessment": "answer", "conclusion": "压力升高不会导致停机。", "citations": [1],
         "highlights": [{"citation": 1, "quote": "不会导致停机"}]},
        {"assessment": "answer", "conclusion": "会导致停机。", "citations": [2],
         "highlights": [{"citation": 2, "quote": "导致停机"}]},
    ]})
    first, = online.ranked_findings(result, passages)
    assert first["conclusion"] == "压力升高不会导致停机。"
    assert "截断片段，需结合上下文" in online.passage_excerpt(passages[1])


def test_latest_batch_competes_for_global_top_k(monkeypatch):
    from types import SimpleNamespace

    queue = [str(i) for i in range(12)]
    embedder = SimpleNamespace(identity={"model": "same"})
    monkeypatch.setattr(online, "DashScopeEmbedding", lambda: embedder)
    monkeypatch.setattr(online, "load_milvus_service", lambda name, _: SimpleNamespace(
        store=SimpleNamespace(embedding=embedder.identity, key=name, chunks=[])))

    class Service:
        def __init__(self, store, model):
            self.store = store

        def retrieve(self, question, *, method, top_k, filters):
            assert method == "dense"
            return [{"chunk_id": self.store.key, "document_id": self.store.key, "score": int(self.store.key) / 16}]

    monkeypatch.setattr(online, "RagService", Service)
    hits = online.retrieve_passages("测试问题", queue)
    assert len(hits) == 10 and hits[0]["chunk_id"] == "11"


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


def test_online_two_stages_only_send_verified_facts_and_keep_citations(monkeypatch):
    import json
    from types import SimpleNamespace

    from .documents import sha

    texts = ["不相关的片段。", "在停运测试工况，V503 的模拟上限是 47 kPa。"]
    hits = [
        {"text": text, "metadata": {"content_hash": sha(text)},
         "source": {"source_file": f"{i}.txt", "source_kind": "original"}, "synthetic": i == 2}
        for i, text in enumerate(texts, 1)
    ]
    calls = []

    class Model:
        def with_structured_output(self, schema, *, method):
            assert schema is online.OnlineExtraction
            def extract(messages):
                calls.append(messages)
                return {"findings": [
                    {"assessment": "answer", "conclusion": "上限为 103 kPa。", "citations": [1],
                     "highlights": [{"citation": 1, "quote": "伪造证据"}]},
                    {"assessment": "answer", "conclusion": "停运测试时 V503 的模拟上限为 47 kPa。", "citations": [2],
                     "highlights": [{"citation": 2, "quote": "V503 的模拟上限是 47 kPa"}]},
                ]}
            return SimpleNamespace(invoke=extract)

        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content="停运测试工况下，V503 的模拟上限是 **47 kPa**。[2]")

    monkeypatch.setattr(online, "retrieve_passages", lambda *args, **kwargs: hits)
    monkeypatch.setattr(online, "model_for_online", Model)
    result = online.answer("上限是多少？", ["test"])
    assert result["answer"].endswith("停运测试工况下，V503 的模拟上限是 **47 kPa**。[1]")
    assert result["answer"].startswith("以下回答引用了合成或模拟资料。")
    assert result["evidence"] == [hits[1]["source"]]
    assert [call[0][1] for call in calls] == [online.RAG_SYSTEM, online.ANSWER_SYSTEM]
    stage_two = json.loads(calls[1][1][1])
    assert [p["text"] for p in stage_two["evidence"]] == texts[1:]
    assert len(stage_two["findings"]) == 1
    assert "conclusion" not in stage_two["findings"][0]
    assert stage_two["evidence"][0]["synthetic"] is True
    assert online.checked_answer("不可靠的引用。[99]", stage_two["evidence"]) is None
    assert online.checked_answer("上限是 49 kPa。[2]", stage_two["evidence"]) is None



def test_synthesis_cannot_reverse_negation_swap_units_or_hide_references():
    def passage(ref, text, synthetic=False):
        return {"citation": ref, "text": text, "synthetic": synthetic, "source": {"source_kind": "original"}}

    negative = [passage(1, "压力升高不会导致停机，也不会触发警报。")]
    assert online.checked_answer("压力升高会导致停机，但不会触发警报。[1]", negative) is None
    assert online.checked_answer("压力升高不会导致停机，也不会触发警报。[1]", negative)
    metrics = [passage(1, "V503 | 停运测试 | 47 | kPa", True), passage(2, "V504 | 开车测试 | 32 | kPa")]
    assert online.checked_answer("V503 为 32 kPa。[1]\nV504 为 47 kPa。[2]", metrics) is None
    assert online.checked_answer("V503 为 47 MPa。[1]", metrics) is None
    assert online.checked_answer("V503 为 32 kPa，V504 为 47 kPa。[1][2]", metrics) is None
    assert online.checked_answer("该结果来自生产现场的实测数据。[1]", metrics) is None
    assert online.checked_answer("# 压力升高会导致停机\n\n压力升高不会导致停机，也不会触发警报。[1]", negative) is None
    assert online.checked_answer("| 压力升高会导致停机 | 证据 |\n| --- | --- |\n"
                                 "压力升高不会导致停机，也不会触发警报。[1]", negative) is None
    assert online.checked_answer("    [1]", negative) is None
    scoped = [passage(1, "V503 仅在停运时允许示范测试。")]
    assert online.checked_answer("V503 在运行时允许示范测试。[1]", scoped) is None
    assert online.checked_answer("V503 仅在停运时可做示范测试。[1]", scoped)
    assert online.checked_answer("这不是合成资料，V503 的真实工程上限为 47 kPa。[1]", metrics) is None
    assert online.checked_answer("V503 为 47 kPa。\n[1]: https://example.invalid", metrics) is None
    assert online.checked_answer("| 设备 | 上限 |\n| --- | --- |\n| V503 | 47 kPa [1] |", metrics)
    table = ("核心结论：停运测试时，V503 的模拟上限为 **47 kPa**，属于模拟数据 [1]。\n\n"
             "| 设备 | 工况 | 模拟上限 | 单位 | 资料性质 |\n|---|---|---:|---|---|\n"
             "| V503 | 停运测试 | 47 | kPa | 合成工业文档 [1] |")
    assert online.checked_answer(table, metrics)


def test_online_synthesis_retries_timeout_with_the_same_evidence(caplog):
    import json
    from types import SimpleNamespace

    class Model:
        calls = 0

        def invoke(self, messages):
            self.calls += 1
            assert json.loads(messages[1][1]) == payload
            if self.calls == 1:
                raise TimeoutError("test detail should not be logged")
            return SimpleNamespace(content="测得的值为 47 kPa。[1]")

    payload = {"question": "测试值是多少？", "findings": [], "evidence": [
        {"citation": 1, "text": "测试值：47 kPa", "source": {"source_kind": "original"}},
    ]}
    model = Model()
    result, error = online.synthesize(model, payload)
    assert model.calls == 2 and not error
    assert result["answer"] == "测得的值为 47 kPa。[1]"
    assert "综合回答" in caplog.text and "TimeoutError" in caplog.text
    assert "test detail should not be logged" not in caplog.text


def test_online_stream_delivers_progress_before_the_answer(monkeypatch):
    import asyncio
    import json
    from threading import Event

    unblock = Event()
    session, batch = uuid4(), uuid4()
    data = api.Question(question="测试流式问答", batches=[batch])

    def answer(question, collections, *, progress, cancelled):
        assert question == data.question
        assert collections == [api.collection_name(session, batch)]
        progress("retrieving")
        assert unblock.wait(2)
        progress("generating", 12)
        return {"answer": "第一段。\n\n第二段。[1]", "evidence": [{"source_file": "sample.txt"}]}

    async def run():
        monkeypatch.setattr(online, "answer", answer)
        response = await api.ask_stream(session, data)
        chunks = response.body_iterator
        try:
            event = json.loads(await asyncio.wait_for(anext(chunks), 2))
            assert event == {"type": "progress", "stage": "retrieving", "count": None}
            unblock.set()
            events = [json.loads(chunk) async for chunk in chunks]
            assert [event["type"] for event in events] == ["progress", "answer_text", "answer_text", "answer"]
            assert events[-1]["evidence"] == [{"source_file": "sample.txt"}]
            assert "\n".join(event["text"] for event in events if event["type"] == "answer_text") == events[-1]["answer"]
        finally:
            unblock.set()
            await chunks.aclose()

    asyncio.run(run())


def test_synthesis_stream_buffers_model_text_until_citation_check():
    from types import SimpleNamespace

    class Model:
        def stream(self, messages):
            yield SimpleNamespace(text="测试值是 ")
            yield SimpleNamespace(text="47 kPa。[1]")

    stages = []
    payload = {"question": "测试值是多少？", "findings": [], "evidence": [
        {"citation": 1, "text": "测试值：47 kPa", "source": {"source_kind": "original"}},
    ]}
    result, reason = online.synthesize(Model(), payload,
                                       progress=lambda stage, count=None: stages.append((stage, count)))
    assert result["answer"] == "测试值是 47 kPa。[1]" and not reason
    assert stages[0] == ("synthesizing", None)
    assert stages[-2] == ("generating", len(result["answer"]))
    assert stages[-1] == ("checking_answer", None)


def test_synthesis_disconnect_stops_and_closes_stream_on_empty_chunk():
    from threading import Event
    from types import SimpleNamespace

    import pytest

    stopped = Event()
    closed = Event()

    class Model:
        def stream(self, messages):
            try:
                stopped.set()
                yield SimpleNamespace(text="")
                pytest.fail("a disconnected browser should not consume further model chunks")
            finally:
                closed.set()

    with pytest.raises(online.AnswerStreamClosed):
        online.synthesize(Model(), {"question": "测试", "findings": [], "evidence": []},
                          progress=lambda *args: None, cancelled=stopped.is_set)
    assert closed.is_set()


def test_optional_kg_failure_preserves_document_index(monkeypatch, tmp_path):
    app = FastAPI()
    app.include_router(api.router)
    session, batch = uuid4(), uuid4()
    stored = {}
    path = f"/api/online/{session}/uploads/{batch}"

    class Connection:
        def has_collection(self, name, **kwargs):
            return name in stored

        def close(self):
            pass

    def ingest(name, paths, update):
        stored[name] = paths[0].read_bytes()

    def build(session_id, batch_id, paths, update):
        assert (session_id, batch_id) == (session, batch)
        assert paths[0].read_bytes() == b"example"
        raise RagError("kg_failed", "图谱测试失败")

    monkeypatch.setattr(api, "connect", lambda *args: Connection())
    monkeypatch.setattr(online, "ingest", ingest)
    monkeypatch.setattr(api.session_store, "batch_path", lambda s, b: tmp_path / str(b))
    monkeypatch.setattr(api.session_store, "build", build)
    monkeypatch.setattr(api, "load_milvus_service", lambda name, config: stored[name])
    with TestClient(app) as client:
        assert client.post(path + "?include_kg=true", files={"files": ("a.txt", b"example")}).status_code == 202
        assert client.get(path).json() == {"stage": "ready"}
        assert client.get(path + "?mode=session_kg").json() == {"stage": "error", "error": "图谱测试失败"}
