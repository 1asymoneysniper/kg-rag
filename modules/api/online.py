"""Knowledge-base document, review and scoped conversation APIs."""

import asyncio
import hashlib
import json
import logging
import re
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.routing import APIRoute
from langgraph.checkpoint.sqlite import SqliteSaver
from langsmith import tracing_context
from pydantic import BaseModel, Field

from agent.workflow import run
from modules.online_kg.phase1.viewer import render_html
from modules.rag import online
from modules.rag.documents import IMPORT_FORMATS, MAX_DOCUMENT_BYTES
from modules.session_kg import storage as session_store

from . import catalog

chat_locks = [Lock() for _ in range(64)]
MAX_FILES = 8
MAX_BATCH_BYTES = 128 * 1024 * 1024
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Access:
    owner: str
    local: bool

    def owns(self, row):
        # Older versions had no account or browser identifier.
        return row["owner"] == self.owner if row["owner"] else self.local

    def visible(self, row):
        return self.owns(row) or row["review"] == "approved"

    def require_ready(self, row):
        if not self.visible(row):
            raise HTTPException(403, "文档未共享或无权访问")
        if not ready(row):
            raise HTTPException(409, "本地图谱和向量索引尚未就绪")


def ready(row):
    return row["stage"] == row["graph"] == row["vectors"] == "ready"


def public_doc(row):
    data = dict(row)
    data.pop("owner", None)
    data["available"] = ready(row)
    data["shared"] = ready(row) and row["review"] == "approved"
    if not data["shared"]:
        data["formal"] = "未授权"
    return data


class WorkspaceRoute(APIRoute):
    def get_route_handler(self):
        handler = self.upload_handler()

        async def workspace(request: Request):
            token = request.cookies.get("hydrosafe_workspace", "")
            fresh = not re.fullmatch(r"[0-9a-f]{64}", token)
            if fresh:
                token = secrets.token_hex(32)
            local = bool(request.client and request.client.host in {"127.0.0.1", "::1"})
            request.state.access = Access(hashlib.sha256(token.encode()).hexdigest(), local)
            response = await handler(request)
            if fresh:
                response.set_cookie(
                    "hydrosafe_workspace",
                    token,
                    httponly=True,
                    samesite="strict",
                    max_age=31536000,
                    path="/api/online",
                )
            response.headers["Cache-Control"] = "no-store"
            return response

        return workspace

    def upload_handler(self):
        handler = super().get_route_handler()
        if "/uploads/" not in self.path or "POST" not in self.methods:
            return handler

        async def limited(request: Request):
            # Include room for multipart file names and other framing bytes.
            budget = MAX_BATCH_BYTES + 1024 * 1024
            content_length = request.headers.get("content-length", "")
            if content_length.isdecimal() and int(content_length) > budget:
                raise HTTPException(413, "上传请求超过批次大小限制。")

            async def receive():
                nonlocal budget
                message = await request.receive()
                budget -= len(message.get("body", b""))
                if budget < 0:
                    raise HTTPException(413, "上传请求超过批次大小限制。")
                return message

            return await handler(Request(request.scope, receive=receive))

        return limited


router = APIRouter(prefix="/api/online", tags=["online"], route_class=WorkspaceRoute)


review_router = APIRouter(prefix="/api/online")


class BaseName(BaseModel):
    name: str = Field(min_length=1, max_length=80)


@router.get("/bases")
@review_router.get("/bases")
def bases():
    with catalog.db() as con:
        return [dict(row) for row in con.execute("SELECT * FROM bases ORDER BY rowid")]


@router.post("/bases")
def create_base(data: BaseName):
    name = data.name.strip()
    if not name:
        raise HTTPException(422, "请填写知识库名称")
    kb = str(uuid4())
    with catalog.db(True) as con:
        try:
            con.execute("INSERT INTO bases VALUES(?,?)", (kb, name))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "知识库名称已存在") from None
    return dict(id=kb, name=name)


@router.get("/{kb}/documents")
@review_router.get("/{kb}/documents")
def documents(kb: UUID, request: Request, shared_only: bool = False):
    access = getattr(request.state, "access", None)
    with catalog.db() as con:
        catalog.require_base(con, str(kb))
        rows = [
            public_doc(r)
            for r in con.execute("SELECT * FROM docs WHERE kb=? ORDER BY created DESC", (str(kb),))
            if (access is None or access.visible(r))
            and (not shared_only or (ready(r) and r["review"] == "approved"))
        ]
        history = {}
        for event in con.execute(
            "SELECT * FROM events WHERE doc IN (SELECT id FROM docs WHERE kb=?) ORDER BY at", (str(kb),)
        ):
            history.setdefault(event["doc"], []).append(dict(event))
        for row in rows:
            row["events"] = history.get(row["id"], [])
        return rows


@router.post("/{kb}/uploads/{batch}", status_code=202)
def upload(
    request: Request,
    kb: UUID,
    batch: UUID,
    tasks: BackgroundTasks,
    files: Annotated[list[UploadFile], File()],
):
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(422, "每次上传 1 至 8 个文件。")
    with TemporaryDirectory() as directory:
        paths = []
        total = 0
        for index, file in enumerate(files):
            name = Path((file.filename or "").replace("\\", "/")).name
            if (
                len(name.encode()) > 240
                or "\x00" in name
                or Path(name).suffix.lower() not in IMPORT_FORMATS | {".html", ".htm"}
            ):
                raise HTTPException(422, "文件名或格式不受支持。")
            path = Path(directory) / str(index) / name
            path.parent.mkdir()
            with path.open("wb") as out:
                while block := file.file.read(1024 * 1024):
                    total += len(block)
                    if total > MAX_BATCH_BYTES or out.tell() + len(block) > MAX_DOCUMENT_BYTES:
                        raise HTTPException(413, "单份文档最多 64 MiB，每批最多 128 MiB。")
                    out.write(block)
            if not path.stat().st_size:
                raise HTTPException(422, "不能上传空文件。")
            paths.append(path)
        rows = catalog.register(str(kb), str(batch), paths, request.state.access.owner)
    for row in rows:
        tasks.add_task(catalog.process, row)
    return [public_doc(row) for row in rows]


@router.post("/{kb}/documents/{doc}/retry")
def retry(request: Request, kb: UUID, doc: UUID, tasks: BackgroundTasks):
    with catalog.db() as con:
        if not request.state.access.owns(catalog.document(con, str(kb), str(doc))):
            raise HTTPException(403, "无权重试该文档")
    row = catalog.retry(str(kb), str(doc))
    tasks.add_task(catalog.process, row)
    return public_doc(row)


class Decision(BaseModel):
    action: Literal["approved", "rejected", "resubmit"]
    revision: int = Field(ge=0)
    actor: str = Field(min_length=1, max_length=80, pattern=r"\S")
    note: str = Field(default="", max_length=1000)


@review_router.post("/{kb}/documents/{doc}/decision")
def decision(kb: UUID, doc: UUID, data: Decision):
    return public_doc(catalog.decide(str(kb), str(doc), data))


def snapshot(kb, doc, access):
    with catalog.db() as con:
        row = catalog.document(con, str(kb), str(doc))
    if access is not None:
        access.require_ready(row)
    if row["stage"] != "ready":
        raise HTTPException(409, "图谱尚未就绪")
    return session_store.export_snapshot(kb, doc)


@review_router.get("/{kb}/graphs/{doc}")
def preview(kb: UUID, doc: UUID):
    return snapshot(kb, doc, None)


@router.get("/{kb}/graphs/{doc}")
def graph_view(request: Request, kb: UUID, doc: UUID):
    return snapshot(kb, doc, request.state.access)


@router.get("/{kb}/graphs/{doc}/html", response_class=HTMLResponse)
def graph_html(request: Request, kb: UUID, doc: UUID, download: bool = False):
    headers = {
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'self'; sandbox allow-scripts",
    }
    if download:
        headers["Content-Disposition"] = f'attachment; filename="kg-{doc.hex}.html"'
    return HTMLResponse(render_html(snapshot(kb, doc, request.state.access)), headers=headers)


class Question(BaseModel):
    model_config = {"extra": "forbid"}
    question: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    knowledge_base_id: UUID
    document_ids: list[UUID] = Field(max_length=256)
    channel: Literal["workspace", "debug"] = "workspace"
    message_id: UUID = Field(default_factory=uuid4)


def scope(con, kb, docs, access):
    catalog.require_base(con, kb)
    for doc in docs:
        access.require_ready(catalog.document(con, kb, doc))
    return json.dumps(sorted(set(docs)))


@router.get("/{kb}/chats")
def chats(request: Request, kb: UUID, channel: Literal["workspace", "debug"] = "workspace"):
    with catalog.db() as con:
        return [
            dict(
                id=row["id"],
                title=row["title"],
                updated=row["updated"],
                document_ids=json.loads(row["scope"]),
            )
            for row in con.execute(
                "SELECT * FROM chats WHERE kb=? AND channel=? ORDER BY updated DESC", (str(kb), channel)
            )
            if request.state.access.owns(row)
        ]


def history(con, session):
    return [
        json.loads(row["payload"])
        for row in con.execute("SELECT payload FROM turns WHERE chat=? ORDER BY rowid", (session,))
    ]


@router.get("/{kb}/chats/{session}")
def messages(request: Request, kb: UUID, session: UUID):
    with catalog.db() as con:
        row = con.execute(
            "SELECT scope,owner FROM chats WHERE id=? AND kb=?", (str(session), str(kb))
        ).fetchone()
        if not row or not request.state.access.owns(row):
            raise HTTPException(404, "对话不存在")
        scope(con, str(kb), json.loads(row["scope"]), request.state.access)
        return history(con, str(session))


def checkpoint():
    return sqlite3.connect(catalog.HOME / "memory.sqlite", timeout=20, check_same_thread=False)


@router.delete("/{kb}/chats/{session}")
def delete(request: Request, kb: UUID, session: UUID):
    with chat_locks[session.int % len(chat_locks)], catalog.db(True) as con:
        row = con.execute("SELECT owner FROM chats WHERE id=? AND kb=?", (str(session), str(kb))).fetchone()
        if not row or not request.state.access.owns(row):
            raise HTTPException(404, "对话不存在")
        con.execute("DELETE FROM chats WHERE id=?", (str(session),))
        con.execute("DELETE FROM turns WHERE chat=?", (str(session),))
        with closing(checkpoint()) as connection:
            SqliteSaver(connection).delete_thread(str(session))
    return {"deleted": True}


def validate(session, data, access):
    kb = str(data.knowledge_base_id)
    docs = sorted({str(d) for d in data.document_ids})
    with catalog.db() as con:
        selection = scope(con, kb, docs, access)
        row = con.execute("SELECT * FROM chats WHERE id=?", (str(session),)).fetchone()
        if row and not access.owns(row):
            raise HTTPException(403, "无权访问该对话")
        if row and (row["kb"], row["scope"], row["channel"]) != (kb, selection, data.channel):
            raise HTTPException(409, "知识库或文档范围发生变化，请新建对话。")
    return kb, docs


def execute(session, data, progress, access):
    with chat_locks[session.int % len(chat_locks)]:
        kb, docs = validate(session, data, access)
        sid = str(session)
        with catalog.db(True) as con:
            con.execute(
                "INSERT OR IGNORE INTO chats(id,kb,scope,channel,title,updated,owner) VALUES(?,?,?,?,?,?,?)",
                (sid, kb, json.dumps(docs), data.channel, data.question[:50], time.time(), access.owner),
            )
            existing = con.execute(
                "SELECT chat,payload FROM turns WHERE id=?", (str(data.message_id),)
            ).fetchone()
            if existing:
                turn = json.loads(existing["payload"])
                if existing["chat"] != sid or turn["text"] != data.question:
                    raise HTTPException(409, "消息编号已使用，请重新发送。")
                return turn
            prior = history(con, sid)
        with closing(checkpoint()) as connection, tracing_context(enabled=False):
            result = run(data.question, kb, docs, prior, SqliteSaver(connection), sid, progress)
        result.update(id=str(data.message_id), text=data.question)
        with catalog.db(True) as con:
            con.execute(
                "INSERT INTO turns VALUES(?,?,?,?)",
                (result["id"], sid, time.time(), json.dumps(result, ensure_ascii=False)),
            )
            con.execute("UPDATE chats SET updated=? WHERE id=?", (time.time(), sid))
        return result


@router.post("/{session}/ask")
def ask(request: Request, session: UUID, data: Question):
    return execute(session, data, lambda stage: None, request.state.access)


@router.post("/{session}/ask/stream")
async def ask_stream(session: UUID, data: Question, request: Request):
    access = request.state.access
    validate(session, data, access)

    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        disconnected = Event()

        def emit(event):
            if not disconnected.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, event)

        def progress(stage):
            if disconnected.is_set():
                raise online.AnswerStreamClosed()
            emit(dict(type="progress", stage=stage))

        def worker():
            try:
                result = execute(session, data, progress, access)
                for block in re.split(r"(?<=\n)\n", result["answer"]):
                    emit(dict(type="answer_text", text=block))
                emit(dict(type="answer", **result))
            except online.AnswerStreamClosed:
                pass
            except Exception as exc:
                log.exception("Knowledge query failed")
                message = (
                    exc.detail if isinstance(exc, HTTPException) else "问答失败，请检查模型或索引后重试。"
                )
                emit(dict(type="error", message=message))
            finally:
                emit(None)

        task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
            await task
        finally:
            disconnected.set()
            task.cancel()

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
