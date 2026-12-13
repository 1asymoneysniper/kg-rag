"""Upload and query RAG documents from one browser conversation."""
import asyncio
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event, Lock
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.routing import APIRoute
from fastapi.responses import HTMLResponse, StreamingResponse
from langsmith import tracing_context
from pydantic import BaseModel, Field

from modules.online_kg.dual import dual_answer
from modules.online_kg.phase1.viewer import render_html
from modules.session_kg import storage as session_store
from modules.session_kg.query import answer as session_answer
from modules.rag import online
from modules.rag.contracts import QueryText
from modules.rag.documents import IMPORT_FORMATS, MAX_DOCUMENT_BYTES, RagError, stable_id
from modules.rag.milvus_store import connect, env_connection
from modules.rag.retriever import load_milvus_service

workers = BoundedSemaphore(2)
job_lock = Lock()
active_jobs = {}
failures = {}
MAX_FILES = 8
MAX_BATCH_BYTES = 128 * 1024 * 1024
log = logging.getLogger(__name__)


class UploadLimitRoute(APIRoute):
    def get_route_handler(self):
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


router = APIRouter(prefix="/api/online", tags=["online"], route_class=UploadLimitRoute)


def collection_name(session: UUID, batch: UUID):
    return f"online_{session.hex}_{batch.hex}"


def process(collection, paths, local=None):
    def update(stage):
        with job_lock:
            active_jobs[collection] = stage

    failure = None
    try:
        with workers:
            if local:
                session_store.build(*local, paths, update)
            else:
                online.ingest(collection, paths, update)
    except RagError as exc:
        failure = str(exc)
    except Exception as exc:
        log.error("Online document ingestion failed (%s)", type(exc).__name__)
        failure = "索引构建失败，请重新上传。"
    finally:
        with job_lock:
            if failure:
                if len(failures) >= 256:
                    failures.pop(next(iter(failures)))
                failures[collection] = failure
            active_jobs.pop(collection, None)


def process_upload(directory, paths, jobs):
    with directory:
        for collection, local in jobs:
            process(collection, paths, local)


@router.post("/{session}/uploads/{batch}", status_code=202)
def upload(session: UUID, batch: UUID, tasks: BackgroundTasks,
           files: Annotated[list[UploadFile], File()], mode: Literal["uploads", "session_kg"] = "uploads",
           include_kg: bool = False):
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(422, f"每次上传 1 至 {MAX_FILES} 个文件。")
    jobs = []
    if mode == "uploads":
        jobs.append((collection_name(session, batch), None))
    if include_kg or mode == "session_kg":
        jobs.append((session_store.batch_path(session, batch), (session, batch)))
    with job_lock:
        if any(key in active_jobs or key in failures for key, _ in jobs):
            raise HTTPException(409, "批次号已使用。")
        for key, _ in jobs:
            active_jobs[key] = "uploading"
    directory = None
    try:
        if any(local and key.exists() for key, local in jobs):
            raise HTTPException(409, "批次号已使用。")
        if mode == "uploads":
            collection = collection_name(session, batch)
            client = connect(*env_connection())
            try:
                if client.has_collection(collection, timeout=15):
                    raise HTTPException(409, "批次号已使用。")
            finally:
                client.close()
        directory = TemporaryDirectory(prefix="hydrosafe-online-")
        paths = []
        total = 0
        for index, upload_file in enumerate(files):
            name = Path((upload_file.filename or "").replace("\\", "/")).name
            suffix = Path(name).suffix.lower()
            if not name or len(name.encode()) > 240 or "\x00" in name or suffix not in IMPORT_FORMATS | {".html", ".htm"}:
                raise HTTPException(422, "文件名或格式不受支持。")
            path = Path(directory.name) / str(index) / name
            path.parent.mkdir()
            size = 0
            with path.open("wb") as output:
                while data := upload_file.file.read(1024 * 1024):
                    size += len(data)
                    total += len(data)
                    if size > MAX_DOCUMENT_BYTES or total > MAX_BATCH_BYTES:
                        raise HTTPException(413, "单份文档最多 64 MiB，每批最多 128 MiB。")
                    output.write(data)
            if not size:
                raise HTTPException(422, "不能上传空文件。")
            paths.append(path)
        tasks.add_task(process_upload, directory, paths, jobs)
    except Exception as exc:
        if directory:
            directory.cleanup()
        with job_lock:
            for key, _ in jobs:
                active_jobs.pop(key, None)
        if isinstance(exc, RagError):
            raise HTTPException(503, str(exc)) from None
        raise
    return {"stage": "uploading"}


@router.get("/{session}/uploads/{batch}")
def status(session: UUID, batch: UUID, mode: Literal["uploads", "session_kg"] = "uploads", details: bool = False):
    local = mode == "session_kg"
    collection = session_store.batch_path(session, batch) if local else collection_name(session, batch)
    with job_lock:
        if stage := active_jobs.get(collection):
            return {"stage": stage}
        if failure := failures.get(collection):
            return {"stage": "error", "error": failure}
    if local:
        if collection.is_dir():
            return {"stage": "ready"}
        return {"stage": "error", "error": "本地索引未就绪，请重新上传。"}
    try:
        service = load_milvus_service(collection, env_connection())
    except RagError as exc:
        if exc.code in {"index_missing", "index_corrupt"}:
            return {"stage": "error", "error": "上传任务未完成，请重新上传。"}
        raise HTTPException(503, str(exc)) from None
    if details:
        documents = {}
        for chunk in service.store.chunks:
            doc = documents.setdefault(chunk.document_id, {"id": chunk.document_id, "chunks": 0})
            doc["chunks"] += 1
        return {"stage": "ready", "documents": [documents.get(stable_id(collection, index), {"id": stable_id(collection, index), "chunks": 0}) for index in range(MAX_FILES)]}
    return {"stage": "ready"}


@router.get("/{session}/graphs/{batch}")
def graph_view(session: UUID, batch: UUID, source_file: str | None = None, details: bool = False):
    if not session_store.batch_path(session, batch).is_dir():
        raise HTTPException(404, "此会话下没有该图谱。")
    if source_file is not None or details:
        try:
            snapshot = (session_store.document_snapshot(session, batch, source_file)
                        if source_file is not None else session_store.export_snapshot(session, batch))
        except FileNotFoundError:
            raise HTTPException(404, "此图谱中没有该文档。") from None
        return snapshot if details else {"nodes": snapshot["nodes"], "edges": snapshot["edges"]}
    return session_store.viewer(session, batch)


@router.get("/{session}/graphs/{batch}/html", response_class=HTMLResponse)
def graph_html(session: UUID, batch: UUID, download: bool = False, source_file: str | None = None):
    try:
        snapshot = (session_store.document_snapshot(session, batch, source_file) if source_file is not None
                    else session_store.export_snapshot(session, batch))
    except FileNotFoundError:
        raise HTTPException(404, "此会话下没有该图谱。") from None
    headers = {
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                                   "style-src 'unsafe-inline'; frame-ancestors 'self'; sandbox allow-scripts",
    }
    if download:
        headers["Content-Disposition"] = f'attachment; filename="kg-{batch.hex}.html"'
    return HTMLResponse(render_html(snapshot), headers=headers)


class Question(BaseModel):
    question: QueryText
    batches: list[UUID] = Field(default_factory=list, max_length=32)
    mode: Literal["uploads", "kg_rag", "session_kg"] = "uploads"


def ready_collections(session, batches):
    if not batches:
        raise HTTPException(422, "请选择就绪的文档批次。")
    collections = [collection_name(session, batch) for batch in dict.fromkeys(batches)]
    with job_lock:
        if any(collection in active_jobs or collection in failures for collection in collections):
            raise HTTPException(409, "请在文档索引就绪后提问。")
    return collections


def resolve_collections(session, data):
    if data.mode == "session_kg":
        if not data.batches or not all(session_store.batch_path(session, batch).is_dir() for batch in data.batches):
            raise HTTPException(409, "请选择本会话已就绪的图谱批次。")
        return list(dict.fromkeys(data.batches))
    return ready_collections(session, data.batches) if data.mode == "uploads" else []


def run_answer(session, data, collections, **options):
    if data.mode == "kg_rag":
        return dual_answer(data.question, **options)
    if data.mode == "session_kg":
        return session_answer(data.question, session, collections, **options)
    return online.answer(data.question, collections, **options)


@router.post("/{session}/ask")
def ask(session: UUID, data: Question):
    collections = resolve_collections(session, data)
    try:
        with tracing_context(enabled=False):
            return run_answer(session, data, collections)
    except RagError as exc:
        if exc.code == "index_missing":
            raise HTTPException(409, "此会话中有文档索引不可用，请重新上传。") from None
        raise HTTPException(503, str(exc)) from None

@router.post("/{session}/ask/stream")
async def ask_stream(session: UUID, data: Question):
    collections = resolve_collections(session, data)

    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        disconnected = Event()

        def emit(event):
            if not disconnected.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, event)

        def progress(stage, count=None):
            if disconnected.is_set():
                raise online.AnswerStreamClosed()
            emit({"type": "progress", "stage": stage, "count": count})

        def run():
            try:
                with tracing_context(enabled=False):
                    result = run_answer(session, data, collections, progress=progress, cancelled=disconnected.is_set)
                # Only checked Markdown (or the established evidence fallback)
                # is published. Keep complete paragraphs and table blocks together.
                for block in re.split(r"(?<=\n)\n", result["answer"]):
                    emit({"type": "answer_text", "text": block})
                emit({"type": "answer", **result})
            except online.AnswerStreamClosed:
                pass
            except RagError as exc:
                message = "此会话中有文档索引不可用，请重新上传。" if exc.code == "index_missing" else str(exc)
                emit({"type": "error", "message": message})
            except Exception as exc:
                log.error("Online answer stream failed (%s)", type(exc).__name__)
                emit({"type": "error", "message": "问答暂时失败，请重新发送。"})
            finally:
                emit(None)

        worker = asyncio.create_task(asyncio.to_thread(run))
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
            await worker
        finally:
            disconnected.set()
            worker.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
