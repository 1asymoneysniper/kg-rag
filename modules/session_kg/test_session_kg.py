import json
import re
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from modules.api import catalog
from modules.api.main import app, review_app
from modules.online_kg import dual
from modules.online_kg.phase3.answer import synthesize

from . import query, storage


class Embedding:
    identity = {"dimension": 2}

    def __init__(self, config):
        pass

    def encode_documents(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    def encode_query(self, query):
        return self.encode_documents([query])[0]

    def close(self):
        pass


def test_upload_snapshot_query_and_session_isolation(tmp_path, monkeypatch):
    session, batch, other = uuid4(), uuid4(), uuid4()

    def extract(paths, cache, update):
        update("extracting")
        return [
            dict(
                text=paths[0].read_text(),
                source=dict(source_file="设备.txt", document_id="d", chunk_id="c", record_key="r"),
                entities=[["EQU", "分离器", 0, 3], ["EQUN", "V-201", 4, 9]],
                triples=[[0, "对应", 1]],
            )
        ]

    monkeypatch.setattr(storage, "BASE", tmp_path)
    monkeypatch.setattr(storage, "extract", extract)
    monkeypatch.setattr(storage, "clean", lambda rows, cache: rows[0].update(verified=rows[0]["triples"]))
    for module in (query, storage):
        monkeypatch.setattr(module, "LocalEmbedding", Embedding)
    monkeypatch.setattr(
        dual, "synthesize", lambda *args, **kw: synthesize(*args, model_factory=lambda: None, **kw)
    )
    monkeypatch.setattr(catalog, "HOME", tmp_path)
    catalog.initialize()
    client = TestClient(app)
    reviewer = TestClient(review_app)
    session = catalog.DEFAULT
    root = f"/api/online/{session}"
    url = f"{root}/uploads/{batch}"
    response = client.post(
        url, files=[("files", ("设备.txt", "分离器 V-201")), ("files", ("备用.txt", "分离器 V-201"))]
    )
    assert response.status_code == 202
    batch, rejected = [item["id"] for item in response.json()]
    docs = client.get(root + "/documents").json()
    assert all(d["review"] == "pending" and d["relations"] == 1 for d in docs)
    graph_url = f"{root}/graphs/{batch}"
    peer = TestClient(app)
    assert all(d["available"] and not d["shared"] and "owner" not in d for d in docs)
    assert peer.get(root + "/documents").json() == []
    assert client.get(root + "/documents?shared_only=true").json() == []
    assert client.get(graph_url).status_code == 200
    assert peer.get(graph_url).status_code == 403
    pending = dict(question="V-201 对应什么设备？", knowledge_base_id=session, document_ids=[batch])
    local_chat = str(uuid4())
    ask_url = f"/api/online/{local_chat}/ask"
    assert peer.post(ask_url + "/stream", json=pending).status_code == 403
    assert client.post(ask_url, json=pending).json()["retrieval"] == dict(graph=1, documents=1, errors=[])
    assert peer.get(root + "/chats").json() == []
    assert peer.get(root + "/chats/" + local_chat).status_code == 404
    assert peer.delete(root + "/chats/" + local_chat).status_code == 404
    assert reviewer.get(graph_url).status_code == 200
    decision = dict(actor="测试", action="approved", revision=1)
    approve = f"{root}/documents/{batch}/decision"
    assert client.post(approve, json=decision).status_code in (404, 405)
    assert reviewer.post(approve, json=decision).status_code == 200
    assert reviewer.post(approve, json=decision).status_code == 409
    reject = f"{root}/documents/{rejected}/decision"
    assert reviewer.post(reject, json=dict(decision, action="rejected", note="需核对")).status_code == 200
    assert client.get(f"{root}/graphs/{rejected}/html").status_code == 200
    assert peer.get(f"{root}/graphs/{rejected}/html").status_code == 403
    assert peer.get(graph_url).status_code == 200
    shared = peer.get(root + "/documents").json()
    assert len(shared) == 1 and shared[0]["shared"] and shared[0]["formal"] == "待接入"
    assert peer.post(ask_url, json=pending).status_code == 403
    assert peer.post(f"/api/online/{uuid4()}/ask", json=pending).json()["evidence"]
    assert client.get(graph_url).json()["edges"][0]["label"] == "对应"
    assert client.get(graph_url.replace(str(session), str(other))).status_code == 403
    html_url = graph_url + "/html"
    preview = client.get(html_url)
    assert preview.status_code == 200
    assert "content-disposition" not in preview.headers
    downloaded = client.get(html_url + "?download=true")
    assert downloaded.headers["content-disposition"].startswith("attachment;")
    assert downloaded.content == preview.content
    assert client.get(html_url.replace(str(session), str(other))).status_code == 403
    snapshot = json.loads(re.search(r'id="data">(.*?)</script>', preview.text).group(1))
    assert snapshot["storage"] == "session"
    chunk_id = snapshot["edges"][0]["evidence"][0][0]
    assert snapshot["chunks"][0]["id"] == chunk_id
    assert snapshot["mentions"][0]["chunk"] == chunk_id

    records = storage.batch_path(session, batch) / "records.json"
    legacy = json.loads(records.read_text())
    assert legacy["parents"][0]["children"] == [chunk_id]
    del legacy["parents"]  # Old snapshots must remain searchable without re-indexing.
    del legacy["mentions"]
    records.write_text(json.dumps(legacy))
    assert len(storage.export_snapshot(session, batch)["mentions"]) == 2
    question = dict(question="V-201 对应什么设备？", knowledge_base_id=session, document_ids=[batch])
    chat = str(uuid4())
    url = f"/api/online/{chat}/ask"
    assert peer.post(url, json=dict(question, document_ids=[rejected])).status_code == 403
    response = client.post(url, json=question).json()
    assert response["retrieval"] == dict(graph=1, documents=1, errors=[])
    assert {e["channel"] for e in response["evidence"]} == {"document", "graph"}
    assert client.post(url, json=dict(question, document_ids=[])).status_code == 409
    second = str(uuid4())
    assert client.post(f"/api/online/{second}/ask", json=question).json()["evidence"]
    catalog.initialize(recover=True)
    trace = client.post(url, json=dict(question, question="第二条结论来自哪里？")).json()
    assert trace["evidence"][0]["excerpt"] == "分离器 V-201"
    assert client.delete(root + "/chats/" + chat).status_code == 200
    assert client.get(root + "/chats/" + chat).status_code == 404
    assert client.get(root + "/chats/" + second).json()[0]["evidence"]
    assert client.get(graph_url).status_code == 200
    assert (
        reviewer.post(reject, json=dict(decision, action="resubmit", revision=2)).json()["review"]
        == "pending"
    )


def test_document_snapshot_keeps_only_selected_document(monkeypatch):
    snapshot = {
        "chunks": [
            {"id": "a", "source": {"source_file": "a.txt"}},
            {"id": "b", "source": {"source_file": "b.txt"}},
        ],
        "mentions": [{"node": "n1", "chunk": "a"}, {"node": "n3", "chunk": "b"}],
        "nodes": [{"id": "n1"}, {"id": "n2"}, {"id": "n3"}],
        "edges": [
            {"head": "n1", "tail": "n2", "evidence": [["a", 0, 1, 2, 3], ["b", 0, 1, 2, 3]]},
            {"head": "n2", "tail": "n3", "evidence": [["b", 0, 1, 2, 3]]},
        ],
    }
    monkeypatch.setattr(storage, "export_snapshot", lambda session, batch: snapshot)
    selected = storage.document_snapshot("session", "batch", "a.txt")
    assert [item["id"] for item in selected["chunks"]] == ["a"]
    assert [item["id"] for item in selected["nodes"]] == ["n1", "n2"]
    assert len(selected["edges"]) == 1
    assert selected["edges"][0]["evidence"] == [["a", 0, 1, 2, 3]]
