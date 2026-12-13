"""Filtered local retrieval with BM25, exact tags and RRF."""
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from .documents import RagError, TAG_PATTERN

MAX_TOP_K = 100
PROJECTION = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+", re.I)


def terms(text):
    for token in PROJECTION.findall(text.casefold()):
        if token.isascii() or len(token) == 1:
            yield token
        else:
            yield from (token[i:i + 2] for i in range(len(token) - 1))


def tags(text):
    return {match.group().upper() for match in TAG_PATTERN.finditer(text)}


def matches_scope_terms(chunk, terms):
    if not terms:
        return True
    context = " ".join((chunk.text, chunk.metadata.get("section") or "", chunk.metadata.get("process_unit") or ""))
    return all(term in context for term in terms)


@dataclass(frozen=True)
class Filters:
    document_id: str | None = None
    record_id: str | None = None
    document_type: str | None = None
    equipment: str | None = None
    process_unit: str | None = None
    source_refs: tuple[str, ...] = ()
    scope_terms: tuple[str, ...] = ()
    within_sources: tuple[str, ...] | None = None
    originals_only: bool = False
    within_source: str | None = None
    match_any_query_equipment: bool = False

    def matches(self, chunk, equipment):
        return (
            (not self.originals_only or chunk.metadata["source_kind"] == "original")
            and matches_scope_terms(chunk, self.scope_terms)
            and (self.within_sources is None or bool(set(self.within_sources).intersection(chunk.metadata["source_refs"])))
            and (self.within_source is None or self.within_source in chunk.metadata["source_refs"])
            and (self.document_id is None or chunk.document_id == self.document_id)
            and (self.record_id is None or chunk.record_id == self.record_id
                 or self.record_id in chunk.metadata["source_refs"])
            and (self.document_type is None or chunk.document_type == self.document_type)
            and equipment.issubset(chunk.metadata["equipment"])
            and (self.process_unit is None or chunk.metadata["process_unit"] == self.process_unit)
            and (not self.source_refs or bool(set(self.source_refs).intersection(chunk.metadata["source_refs"])))
        )


class KeywordIndex:
    def __init__(self, chunks):
        self.count = len(chunks)
        self.postings = defaultdict(list)
        self.sizes = []
        self.tags = []
        for position, chunk in enumerate(chunks):
            counts = Counter(terms(chunk.text))
            self.sizes.append(sum(counts.values()))
            self.tags.append(tags(chunk.text))
            for term, count in counts.items():
                self.postings[term].append((position, count))
        self.avg = sum(self.sizes) / self.count or 1
        self.dimensions = {term: i for i, term in enumerate(sorted(self.postings), start=1)}

    def _weight(self, position, count):
        normalizer = 1.2 * (0.25 + 0.75 * self.sizes[position] / self.avg)
        return count * 2.2 / (count + normalizer)

    def _idf(self, frequency):
        return math.log1p((self.count - frequency + 0.5) / (frequency + 0.5))

    def document_vectors(self):
        # Reserve dimension zero for chunks without any searchable terms.
        vectors = [{} for _ in self.sizes]
        for term, posting in self.postings.items():
            dimension = self.dimensions[term]
            for position, count in posting:
                vectors[position][dimension] = self._weight(position, count)
        return [vector or {0: 1.0} for vector in vectors]

    def query_vector(self, query):
        return {self.dimensions[term]: self._idf(len(self.postings[term]))
                for term in set(terms(query)) if term in self.dimensions}

    def search(self, query, allowed, top_k):
        scores = defaultdict(float)
        for term in sorted(set(terms(query))):
            posting = self.postings.get(term, ())
            idf = self._idf(len(posting))
            for position, count in posting:
                if position in allowed:
                    scores[position] += idf * self._weight(position, count)
        query_tags = tags(query)
        return sorted(scores.items(),
                      key=lambda item: (-len(query_tags & self.tags[item[0]]), -item[1], item[0]))[:top_k]


def rrf(rankings, max_results, *, bias=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (position, _) in enumerate(ranking, 1):
            scores[position] += 1 / (bias + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:max_results]


class RagService:
    def __init__(self, store, embedder=None):
        self.store = store
        self._embedder = embedder
        self._lock = Lock()
        self.keyword = getattr(store, "keyword", None) or KeywordIndex(store.chunks)
        self.by_source = defaultdict(list)
        for position, chunk in enumerate(store.chunks):
            if chunk.metadata["source_kind"] == "original":
                for ref in chunk.metadata["source_refs"]:
                    self.by_source[ref].append(position)

    def _dense(self):
        with self._lock:
            if self._embedder is None:
                from .embedding import EmbeddingConfig, LocalEmbedding

                if self.store.embedding.get("provider") == "dashscope-cn":
                    from .dashscope import DashScopeEmbedding
                    embedder = DashScopeEmbedding()
                else:
                    embedder = LocalEmbedding(EmbeddingConfig.from_env())
                if embedder.identity != self.store.embedding:
                    raise RagError("embedding_version", "索引与本地 Embedding 模型或配置不兼容。")
                self._embedder = embedder
            return self._embedder

    def status(self):
        detail = {"format": self.store.format, "chunks": len(self.store.chunks), "mapped_records": len(self.by_source),
                  "embedding": {key: self.store.embedding[key] for key in ("model", "version", "dimension")}}
        if collection := getattr(self.store, "collection", None):
            detail.update(backend="milvus", collection=collection)
        try:
            self._dense()
        except RagError as exc:
            return {**detail, "dense_compatible": False, "dense_error": {"code": exc.code, "message": str(exc)}}
        return {**detail, "dense_compatible": True}

    def retrieve(self, query, *, top_k=5, method="hybrid", filters=Filters()):
        if not isinstance(query, str) or len(query) > 256 or not query.strip() or "\x00" in query:
            raise RagError("invalid_arguments", "查询必须包含 1 至 256 个有效字符。")
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K or method not in {"keyword", "dense", "hybrid"}:
            raise RagError("invalid_arguments", "检索模式或数量超出范围。")
        requested_tags = {filters.equipment.upper()} if filters.equipment else set()
        query_tags = set()
        if not (filters.record_id or filters.source_refs):
            query_tags = tags(query)
            if filters.within_source:
                query_tags.discard(filters.within_source.upper())
        alternatives = query_tags if filters.match_any_query_equipment and len(query_tags) > 1 else set()
        requested_tags.update(query_tags - alternatives)
        candidates = [i for i, chunk in enumerate(self.store.chunks) if filters.matches(chunk, requested_tags)
                      and (not alternatives or alternatives.intersection(chunk.metadata["equipment"]))]
        if not candidates:
            return []
        if filters.record_id:
            records = {(self.store.chunks[i].document_id, self.store.chunks[i].record_key) for i in candidates}
            if len(records) > 1:
                raise RagError("ambiguous_source", "记录号对应多个位置，请指定唯一的 document_id。")
        if filters.record_id or filters.source_refs:
            if filters.source_refs:
                # Check each ref separately. A list may legitimately span documents.
                for ref in filters.source_refs:
                    self.locate(ref, filters.document_id)
            return [self.store.chunks[i].hit("exact", None) for i in candidates[:top_k]]
        width = min(len(candidates), max(20, 3 * top_k))
        keyword = []
        if method != "dense":
            if hasattr(self.store, "search_keyword"):
                keyword = self.store.search_keyword(query, candidates, width)
            else:
                keyword = self.keyword.search(query, set(candidates), width)
        dense = self.store.search(self._dense().encode_query(query), candidates, width) if method != "keyword" else []
        ranking = rrf((keyword, dense), top_k) if method == "hybrid" else (keyword or dense)[:top_k]
        return [self.store.chunks[i].hit(method, score) for i, score in ranking]

    def locate(self, ref, document_id=None):
        """Find original records only. One graph ref must resolve to one original record."""
        chunks = [self.store.chunks[i] for i in self.by_source.get(ref, ())
                  if document_id is None or self.store.chunks[i].document_id == document_id]
        if len({(chunk.document_id, chunk.record_key) for chunk in chunks}) > 1:
            raise RagError("ambiguous_source", "图谱来源匹配多条原始记录。")
        return chunks

    def retrieve_by_source_refs(self, source_refs, document_id=None, top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K or not 1 <= len(source_refs) <= 20:
            raise RagError("invalid_arguments", "来源数量或检索数量超出范围。")
        chunks, missing = {}, []
        for ref in dict.fromkeys(source_refs):
            matches = self.locate(ref, document_id)
            if matches:
                chunks.update((c.chunk_id, c) for c in matches)
            else:
                missing.append(ref)
        return {"results": [chunk.hit("exact", None) for chunk in list(chunks.values())[:top_k]],
                "missing_source_refs": missing, "truncated": len(chunks) > top_k}


@lru_cache(maxsize=2)
def _load_service(path):
    try:
        from .vector_store import VectorStore
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise RagError("index_runtime", "本地 RAG 索引需要项目的 NumPy 运行环境。") from None
    return RagService(VectorStore.load(path))


_load_lock = Lock()


def load_service(path):
    if not _load_lock.acquire(timeout=15):
        raise RagError("index_busy", "等待本地 RAG 索引加载超时。")
    try:
        return _load_service(path)
    finally:
        _load_lock.release()


@lru_cache(maxsize=2)
def load_milvus_service(collection, connection):
    from .milvus_store import MilvusStore, connect

    return RagService(MilvusStore.load(connect(*connection), collection))


def configured_service():
    if collection := os.getenv("HAZOP_MILVUS_COLLECTION"):
        from .milvus_store import env_connection

        if not _load_lock.acquire(timeout=15):
            raise RagError("index_busy", "等待 Milvus 集合加载超时。")
        try:
            return load_milvus_service(collection, env_connection())
        finally:
            _load_lock.release()
    path = os.getenv("HAZOP_RAG_INDEX")
    if not path:
        raise RagError("index_missing", "尚未配置本地 RAG 索引（HAZOP_RAG_INDEX）。")
    return load_service(Path(path).expanduser().resolve())
