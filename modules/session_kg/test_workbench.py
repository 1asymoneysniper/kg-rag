from contextlib import contextmanager
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from agent import workflow
from modules.api import catalog
from modules.api.main import app
from modules.session_kg import storage


def test_context_scope_and_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "HOME", tmp_path)
    monkeypatch.setattr(storage, "BASE", tmp_path)
    monkeypatch.setenv("HAZOP_WEB_RULES_ONLY", "1")
    kb = catalog.DEFAULT
    doc = str(uuid4())
    sid = str(uuid4())
    other = str(uuid4())

    @contextmanager
    def retrieval(query, knowledge, docs):
        assert knowledge == kb and docs == [doc]

        def link(query):
            return None, None, []

        def search(query):
            return [
                dict(
                    text="冷低压分离器液位偏高，措施记录。",
                    source={"source_file": "演示.txt", "document_id": doc, "chunk_id": "1"},
                )
            ]

        yield link, None, search

    monkeypatch.setattr(workflow, "retrieval", retrieval)

    def ask(client, text, conversation=sid, knowledge=kb):
        return client.post(
            f"/api/online/{conversation}/ask",
            json=dict(knowledge_base_id=knowledge, document_ids=[doc], question=text),
        )

    with TestClient(app) as client:
        with catalog.db(True) as con:
            con.execute(
                "INSERT INTO docs(id,kb,review,stage,graph,vectors) VALUES(?,?,'approved','ready','ready','ready')",
                (doc, kb),
            )
        assert ask(client, "冷低压分离器液位偏高有哪些原因？").json()["plan"]["target"] == "cause"
        effect = ask(client, "那有什么后果？").json()
        assert effect["plan"]["entity"] == "冷低压分离器"
        assert effect["plan"]["state"] == "液位偏高"
        assert effect["plan"]["direction"] == "outgoing"
        assert ask(client, "有哪些保护措施？").json()["plan"]["relation"] == "保护"
    cookies = client.cookies
    with TestClient(app, cookies=cookies) as client:
        assert "不存在" in ask(client, "第二条措施的原文是什么？").json()["answer"]
        switched = ask(client, "那高压分离器呢？").json()
        assert switched["plan"]["entity"] == "高压分离器"
        assert switched["plan"]["target"] == "safeguard"
        assert switched["evidence"] == []
        assert ask(client, "它有什么问题？", other).json()["plan"]["intent"] == "clarify"
        new = client.post("/api/online/bases", json={"name": "其他库"}).json()["id"]
        assert ask(client, "第二条结论来自哪里？", knowledge=new).status_code == 403
        assert ask(client, "请查找报告中对应的原文。").json()["plan"]["intent"] == "search"


def test_extract_is_ephemeral_and_no_documents_needed(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "HOME", tmp_path)
    monkeypatch.setattr(storage, "BASE", tmp_path)
    monkeypatch.setattr(
        workflow,
        "extract_text",
        lambda text: [dict(entities=[["EQU", "分离器"], ["EQUN", "V-201"]], triples=[[0, "对应", 1]])],
    )
    with TestClient(app) as client:
        data = dict(knowledge_base_id=catalog.DEFAULT, document_ids=[], question="提取关系：分离器 V-201")
        result = client.post(f"/api/online/{uuid4()}/ask", json=data).json()
        assert "分离器 → 对应 → V-201" in result["answer"]
        assert result["tools"][0]["name"] == "extraction_tool"
        assert client.get(f"/api/online/{catalog.DEFAULT}/documents").json() == []


def test_interrupted_job_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "HOME", tmp_path)
    monkeypatch.setattr(storage, "BASE", tmp_path)
    catalog.initialize()
    source = tmp_path / "测试.txt"
    source.write_text("测试内容")
    (row,) = catalog.register(catalog.DEFAULT, str(uuid4()), [source])
    catalog.initialize(recover=True)
    with catalog.db() as con:
        assert catalog.document(con, row["kb"], row["id"])["stage"] == "error"
    retry = catalog.retry(row["kb"], row["id"])
    assert retry["attempts"] == 2
    assert catalog.original(retry).read_text() == "测试内容"


@pytest.mark.parametrize(
    "name,question",
    [
        ("entity_linking_tool", "冷低压分离器液位偏高有哪些原因？"),
        ("kg_search_tool", "冷低压分离器液位偏高有哪些原因？"),
        ("rag_search_tool", "冷低压分离器液位偏高有哪些原因？"),
        ("condition_check_tool", "冷低压分离器液位偏高有哪些原因？"),
        ("extraction_tool", "提取关系：分离器 V-201"),
        ("evidence_lookup_tool", "第二条结论来自哪里？"),
    ],
)
@pytest.mark.parametrize("fail", [False, True])
def test_tool_empty_and_error(tmp_path, monkeypatch, name, question, fail):
    from langchain_core.tools import StructuredTool

    monkeypatch.setattr(catalog, "HOME", tmp_path)
    monkeypatch.setattr(storage, "BASE", tmp_path)
    monkeypatch.setenv("HAZOP_WEB_RULES_ONLY", "1")
    doc = str(uuid4())

    def invoke(tool, args):
        if tool.name == name and fail:
            raise RuntimeError("isolated failure")
        if tool.name == "entity_linking_tool" and name == "kg_search_tool":
            return [{"kind": "EQU", "name": "冷低压分离器"}]
        return []

    monkeypatch.setattr(StructuredTool, "invoke", invoke)
    with TestClient(app) as client:
        with catalog.db(True) as con:
            con.execute(
                "INSERT INTO docs(id,kb,review,stage,graph,vectors) VALUES(?,?,'approved','ready','ready','ready')",
                (doc, catalog.DEFAULT),
            )
        data = dict(knowledge_base_id=catalog.DEFAULT, document_ids=[doc], question=question)
        result = client.post(f"/api/online/{uuid4()}/ask", json=data).json()
        event = next(item for item in result["tools"] if item["name"] == name)
        assert event["status"] == ("error" if fail else "ok")
        assert event["count"] == 0 and not result["evidence"]
        assert event["ms"] >= 0 and event["args"]
