"""Local knowledge bases, immutable document versions and approval history."""

import hashlib
import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4

from fastapi import HTTPException

from modules.rag.documents import ROOT, RagError
from modules.session_kg import storage

HOME = Path(os.getenv("HYDROSAFE_DATA", ROOT / ".rag-index" / "knowledge"))
DEFAULT = "00000000-0000-4000-8000-000000000001"
workers = BoundedSemaphore(2)


@contextmanager
def db(write=False):
    con = sqlite3.connect(HOME / "catalog.sqlite", timeout=20)
    con.row_factory = sqlite3.Row
    try:
        with con:
            if write:
                con.execute("BEGIN IMMEDIATE")
            yield con
    finally:
        con.close()


def initialize(recover=False):
    HOME.mkdir(parents=True, exist_ok=True)
    storage.BASE = HOME / "snapshots"
    with db() as con:
        con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS bases(id TEXT PRIMARY KEY, name TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS docs(
          id TEXT PRIMARY KEY, kb TEXT, batch TEXT, name TEXT, version INTEGER, size INTEGER,
          sha256 TEXT, created REAL, updated REAL, stage TEXT, review TEXT DEFAULT 'waiting',
          graph TEXT DEFAULT 'waiting', vectors TEXT DEFAULT 'waiting', formal TEXT DEFAULT '待接入',
          chunks INTEGER DEFAULT 0, entities INTEGER DEFAULT 0, relations INTEGER DEFAULT 0,
          error TEXT DEFAULT '', attempts INTEGER DEFAULT 1, revision INTEGER DEFAULT 0,
          UNIQUE(kb,name,version), UNIQUE(kb,name,sha256));
        CREATE TABLE IF NOT EXISTS events(
          doc TEXT, at REAL, action TEXT, actor TEXT, note TEXT, attempt INTEGER);
        CREATE TABLE IF NOT EXISTS chats(
          id TEXT PRIMARY KEY, kb TEXT, scope TEXT, channel TEXT, title TEXT, updated REAL);
        CREATE TABLE IF NOT EXISTS turns(
          id TEXT PRIMARY KEY, chat TEXT, at REAL, payload TEXT);
        CREATE INDEX IF NOT EXISTS turns_chat ON turns(chat,at);
        """)
        for table in ("docs", "chats"):
            if "owner" not in {c["name"] for c in con.execute(f"PRAGMA table_info({table})")}:
                con.execute(f"ALTER TABLE {table} ADD COLUMN owner TEXT")
        con.execute("INSERT OR IGNORE INTO bases VALUES (?,?)", (DEFAULT, "企业知识库"))
        if recover:
            for row in con.execute("SELECT * FROM docs WHERE stage NOT IN ('ready','error')").fetchall():
                failure(con, row, "服务中断，请重试")


def require_base(con, kb):
    if not con.execute("SELECT 1 FROM bases WHERE id=?", (kb,)).fetchone():
        raise HTTPException(404, "知识库不存在")


def document(con, kb, doc):
    row = con.execute("SELECT * FROM docs WHERE kb=? AND id=?", (kb, doc)).fetchone()
    if not row:
        raise HTTPException(403, "无权访问该文档或文档不存在")
    return dict(row)


def event(con, row, action, actor="系统", note=""):
    con.execute(
        "INSERT INTO events VALUES(?,?,?,?,?,?)",
        (row["id"], time.time(), action, actor, note, row["attempts"]),
    )


def original(row):
    return HOME / "originals" / row["id"] / row["name"]


def register(kb, batch, paths, owner=None):
    created = []
    try:
        with db(True) as con:
            require_base(con, kb)
            for path in paths:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                prior = con.execute(
                    "SELECT id FROM docs WHERE kb=? AND name=? AND sha256=?", (kb, path.name, digest)
                ).fetchone()
                if prior:
                    raise HTTPException(409, f"{path.name} 已存在，请查看已有版本或重试。")
                version = con.execute(
                    "SELECT coalesce(max(version),0)+1 FROM docs WHERE kb=? AND name=?", (kb, path.name)
                ).fetchone()[0]
                doc = str(uuid4())
                now = time.time()
                con.execute(
                    """INSERT INTO docs(id,kb,batch,name,version,size,sha256,created,updated,stage,owner)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        doc,
                        kb,
                        batch,
                        path.name,
                        version,
                        path.stat().st_size,
                        digest,
                        now,
                        now,
                        "queued",
                        owner,
                    ),
                )
                row = document(con, kb, doc)
                target = original(row)
                target.parent.mkdir(parents=True)
                created.append(row)
                shutil.copyfile(path, target)
                event(con, row, "queued")
        return created
    except Exception:
        for row in created:
            original(row).unlink(missing_ok=True)
        raise


def failure(con, row, reason):
    event(con, row, "error", note=f"{row['stage']} · {reason}")
    con.execute(
        "UPDATE docs SET stage='error',error=?,updated=? WHERE id=?", (reason, time.time(), row["id"])
    )


def validate_snapshot(kb, doc):
    data = storage.export_snapshot(kb, doc)
    chunks = {c["id"]: c["text"] for c in data["chunks"]}
    if not chunks:
        raise ValueError("缺少原文")
    for edge in data["edges"]:
        if not edge["evidence"]:
            raise ValueError("关系缺少证据")
        for cid, a, b, c, d in edge["evidence"]:
            if not (0 <= a < b <= len(chunks[cid]) and 0 <= c < d <= len(chunks[cid])):
                raise ValueError("证据位置无效")
    for chunk in data["chunks"]:
        source = chunk["source"]
        if (
            source["document_id"] != doc
            or source["knowledge_base_id"] != kb
            or source["chunk_id"] != chunk["id"]
        ):
            raise ValueError("文档与证据范围不一致")
    for name in ("aliases", "documents"):
        index = json.loads((storage.batch_path(kb, doc) / (name + ".json")).read_text())
        expected = (
            set(chunks) if name == "documents" else {alias for n in data["nodes"] for alias in n["aliases"]}
        )
        if {item["__id__"] for item in index["data"]} != expected:
            raise ValueError("向量索引与证据不一致")
    return len(chunks), len(data["nodes"]), len(data["edges"])


def process(row):
    kb, doc = row["kb"], row["id"]

    def update(stage):
        with db(True) as con:
            con.execute("UPDATE docs SET stage=?,updated=? WHERE id=?", (stage, time.time(), doc))
            event(con, row, stage)

    try:
        with workers:
            path = original(row)
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("原文哈希不匹配")
            directory = storage.batch_path(kb, doc)
            if directory.is_dir() and row["attempts"] > 1:
                directory.rename(directory.with_name(directory.name + ".failed-" + str(row["attempts"])))
            if not directory.is_dir():
                storage.build(kb, doc, [path], update)
            counts = validate_snapshot(kb, doc)
            with db(True) as con:
                con.execute(
                    """UPDATE docs SET stage='ready',review='pending',graph='ready',vectors='ready',
                    chunks=?,entities=?,relations=?,updated=?,revision=revision+1 WHERE id=?""",
                    (*counts, time.time(), doc),
                )
                event(con, row, "pending")
    except Exception as exc:
        reason = (
            str(exc)
            if isinstance(exc, (RagError, ValueError))
            else f"{type(exc).__name__}，请检查模型与服务配置"
        )
        with db(True) as con:
            failure(con, document(con, kb, doc), reason[:300])


def retry(kb, doc):
    with db(True) as con:
        row = document(con, kb, doc)
        if row["stage"] != "error":
            raise HTTPException(409, "仅处理失败的版本可以重试")
        con.execute(
            "UPDATE docs SET stage='queued',error='',attempts=attempts+1,updated=? WHERE id=?",
            (time.time(), doc),
        )
        row = document(con, kb, doc)
        event(con, row, "retry")
        return row


def decide(kb, doc, decision):
    with db(True) as con:
        row = document(con, kb, doc)
        expected = "rejected" if decision.action == "resubmit" else "pending"
        if row["review"] != expected or row["revision"] != decision.revision:
            raise HTTPException(409, "审批状态已变化，请刷新")
        if row["stage"] != "ready" or row["graph"] != "ready" or row["vectors"] != "ready":
            raise HTTPException(409, "本地索引未就绪")
        if decision.action == "rejected" and not decision.note.strip():
            raise HTTPException(422, "请填写驳回原因")
        if decision.action != "rejected":
            try:
                if hashlib.sha256(original(row).read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("文件版本不一致")
                validate_snapshot(kb, doc)
            except (OSError, ValueError, KeyError) as exc:
                raise HTTPException(409, "原文或索引校验失败") from exc
        state = "pending" if decision.action == "resubmit" else decision.action
        con.execute(
            "UPDATE docs SET review=?,revision=revision+1,updated=? WHERE id=?", (state, time.time(), doc)
        )
        event(con, row, decision.action, decision.actor.strip(), decision.note.strip())
        return document(con, kb, doc)
