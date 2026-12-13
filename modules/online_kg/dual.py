"""Combine the published plant KG and document corpus for online chat."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from modules.rag.documents import ROOT
from modules.rag.online import check_stream
from modules.rag.retriever import configured_service, Filters
from .phase1.database import database
from .phase2.search import search
from .phase3.answer import SYSTEM, field, markdown_context, synthesize

DEFAULT_SCOPE = "5ff207295493528622396e72e856400b"
INSTRUCTIONS = SYSTEM + """
Documents 中的编号是独立检索到的报告或规程原文，也可单独作为引用。
结合两路证据回答。文档结论须由所引原文直接支持，每行独立引用；不得将不同来源拼接成因果链。
保留尚待核对的解析状态和工况。"""


def graph_context(question):
    scope = os.getenv("HAZOP_ONLINE_KG_SCOPE", DEFAULT_SCOPE)
    with database(ROOT, False) as db:
        result = search(db, scope, question)
        return markdown_context(db, scope, result, 9000)


def document_hits(question):
    return configured_service().retrieve(question, top_k=5, method="hybrid", filters=Filters(originals_only=True))


def dual_answer(question, *, progress=None, cancelled=None):
    return retrieve_and_answer(question, graph_context, document_hits, progress, cancelled)


def retrieve_and_answer(question, retrieve_graph, retrieve_documents, progress=None, cancelled=None):
    if progress:
        progress("dual_retrieving")
    check_stream(cancelled)
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        kg = pool.submit(retrieve_graph, question)
        docs = pool.submit(retrieve_documents, question)
        try:
            context, refs = kg.result()
        except Exception as exc:
            logging.getLogger(__name__).warning("KG retrieval failed: %s", type(exc).__name__)
            context, refs = "", {}
            errors.append("图谱")
        try:
            hits = docs.result()
        except Exception as exc:
            logging.getLogger(__name__).warning("Document retrieval failed: %s", type(exc).__name__)
            hits = []
            errors.append("文档")
    check_stream(cancelled)
    kg_count = len(refs)
    for ref in refs.values():
        ref["channel"] = "graph"
    lines = []
    for hit in hits:
        rid = f"R{len(refs)+1}"
        source = hit["source"]
        lines.append(f"- {rid} | {field(source['source_file'])} | {field(source.get('source_kind',''))} | {field(hit['text'])}")
        refs[rid] = dict(channel="document", source=source, excerpt=hit["text"], fact=hit["text"])
    if progress:
        progress("synthesizing")
    if len(errors) == 2:
        raise RuntimeError("两路检索服务均不可用")
    result = synthesize(question, context + "\n\n## Documents\n" + "\n".join(lines), refs, system=INSTRUCTIONS)
    return dict(answer=result["answer"], status=result["status"],
                evidence=[dict(**ref["source"], citation=rid, channel=ref["channel"], excerpt=ref["excerpt"])
                          for rid, ref in result["references"].items()],
                retrieval=dict(graph=kg_count, documents=len(hits), errors=errors))
