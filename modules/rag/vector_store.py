"""Atomic FAISS FlatIP index with read compatibility for legacy NumPy archives."""
import hashlib
import io
import json
import os
import re
import struct
import zlib
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from .documents import Chunk, RagError, stable_id

FORMAT = 4
MAX_ROWS = 50_000
MAX_META = 64 * 1024 * 1024
MAX_VECTORS = 256 * 1024 * 1024
SHA256 = re.compile(r"[a-f0-9]{64}")


def validate_chunk(chunk):
    meta = chunk.metadata
    start, end = meta["start"], meta["end"]
    locator = meta["locator"]
    refs, sentences = meta["source_refs"], meta["source_sentences"]
    anchors = meta["source_anchors"]
    if (not all(isinstance(value, str) and value for value in
                (chunk.document_id, chunk.document_name, chunk.document_type, chunk.text))
            or len(chunk.text) > 510 or not isinstance(locator, dict) or not locator
            or type(start) is not int or type(end) is not int or start < 0 or end - start != len(chunk.text)
            or meta["source_file"] != chunk.document_name or not SHA256.fullmatch(meta["sha256"])
            or not SHA256.fullmatch(meta["content_hash"])
            or chunk.record_key != stable_id(chunk.document_id, locator)
            or chunk.chunk_id != stable_id(chunk.record_key, meta["content_hash"], start, end)
            or meta["source_kind"] not in {"original", "dataset", "mineru_unverified"}
            or not isinstance(meta["equipment"], list) or not all(isinstance(tag, str) for tag in meta["equipment"])
            or not isinstance(refs, list) or not isinstance(sentences, dict) or set(refs) != set(sentences)
            or not isinstance(anchors, dict) or set(anchors) - set(refs)
            or not all(isinstance(ref, str) and ref and type(n) is int and n >= 0 for ref, n in sentences.items())):
        raise ValueError("inconsistent chunk metadata")
    for offset, tokens in anchors.values():
        if (type(offset) is not int or offset < 0 or not isinstance(tokens, list) or not tokens
                or not all(isinstance(token, str) and token for token in tokens)):
            raise ValueError("inconsistent source anchor")
    for cell in meta.get("cell_spans", []):
        if not (type(cell["cell_1_based"]) is int and cell["cell_1_based"] > 0
                and type(cell["start"]) is int and type(cell["end"]) is int and start <= cell["start"] < cell["end"] <= end
                and (cell.get("column") is None or isinstance(cell["column"], str))):
            raise ValueError("inconsistent chunk cell metadata")


def validated_vectors(vectors, count, identity):
    if (vectors.shape != (count, identity["dimension"]) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all() or vectors.nbytes > MAX_VECTORS):
        raise RagError("index_dimension", "索引向量数量或维度不一致，或包含非法值。")
    if identity["normalized"] and not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise RagError("index_dimension", "索引向量未按照 Embedding 配置归一化。")


def limited_read(archive, name, size):
    member = archive.getinfo(name)
    if member.file_size > size:
        raise ValueError("archive member too large")
    return archive.read(member)


def faiss_module():
    try:
        import faiss
    except ImportError:
        raise RagError("index_runtime", "FAISS 索引需要安装 faiss-cpu。") from None
    return faiss


class VectorStore:
    format = FORMAT

    def __init__(self, chunks, vectors, embedding, *, legacy=False, index=None):
        if not 0 < len(chunks) <= MAX_ROWS or len({c.chunk_id for c in chunks}) != len(chunks):
            raise RagError("index_metadata", "索引为空、超限或包含重复片段。")
        validated_vectors(vectors, len(chunks), embedding)
        self.chunks = chunks
        self.format = 3 if legacy else FORMAT
        self.index = index
        self._legacy_vectors = vectors if legacy else None
        if not legacy and self.index is None:
            self.index = faiss_module().IndexFlatIP(embedding["dimension"])
            self.index.add(vectors)
        self.embedding = embedding

    @property
    def vectors(self):
        if self.index is None:
            return self._legacy_vectors
        return self.index.reconstruct_n(0, self.index.ntotal)

    @classmethod
    def build(cls, chunks, embedder):
        if not 0 < len(chunks) <= MAX_ROWS or len(chunks) * embedder.identity["dimension"] * 4 > MAX_VECTORS:
            raise RagError("index_metadata", "索引为空或超过当前向量索引容量。")
        return cls(chunks, embedder.encode_documents([c.text for c in chunks]), embedder.identity)

    def search(self, vector, indices, top_k):
        vector = np.asarray(vector, dtype=np.float32)
        validated_vectors(vector.reshape(1, -1), 1, self.embedding)
        if len(indices) == 0:
            return []
        if self.index is not None:
            faiss = faiss_module()
            selector = faiss.IDSelectorBatch(np.asarray(indices, dtype=np.int64))
            scores, ids = self.index.search(vector.reshape(1, -1), min(top_k, len(indices)),
                                           params=faiss.SearchParameters(sel=selector))
            return [(int(i), float(score)) for i, score in zip(ids[0], scores[0]) if i >= 0]
        values = self.vectors[indices] @ vector
        ranking = np.argsort(-values, kind="stable")[:top_k]
        return [(indices[i], float(values[i])) for i in ranking]

    def save(self, path: Path):
        metadata = json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False).encode()
        if len(metadata) > MAX_META:
            raise RagError("index_metadata", "索引元数据超过当前容量。")
        if self.index is None:
            return VectorStore(self.chunks, self.vectors, self.embedding).save(path)
        members = {"chunks.json": metadata, "index.faiss": faiss_module().serialize_index(self.index).tobytes()}
        descriptor = {
            "format": FORMAT, "count": len(self.chunks), "embedding": self.embedding,
            "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in members.items()},
        }
        if path.exists():
            raise RagError("index_exists", "目标索引已存在，请为新版本选择新文件。")
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=".rag-build-") as temp:
            with ZipFile(temp, "w") as archive:
                archive.writestr("manifest.json", json.dumps(descriptor))
                for name, content in members.items():
                    archive.writestr(name, content, compress_type=ZIP_DEFLATED if name.endswith(".json") else ZIP_STORED)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, path)
            except FileExistsError:
                raise RagError("index_exists", "目标索引已存在，请为新版本选择新文件。") from None

    @classmethod
    def load(cls, path: Path, embedding=None):
        try:
            with ZipFile(path) as archive:
                manifest = json.loads(limited_read(archive, "manifest.json", 64 * 1024))
                member = "vectors.npy" if manifest["format"] == 3 else "index.faiss"
                if sorted(archive.namelist()) != sorted(("chunks.json", "manifest.json", member)):
                    raise ValueError
                if manifest["format"] not in (3, FORMAT):
                    raise RagError("index_version", "索引格式版本不兼容，请重新构建。")
                if embedding is not None and manifest["embedding"] != embedding:
                    raise RagError("embedding_version", "索引与本地 Embedding 模型或配置不兼容。")
                content = {
                    "chunks.json": limited_read(archive, "chunks.json", MAX_META),
                    member: limited_read(archive, member, MAX_VECTORS + 4096),
                }
            if any(hashlib.sha256(value).hexdigest() != manifest["sha256"][key]
                   for key, value in content.items()):
                raise ValueError
            chunks = [Chunk(**item) for item in json.loads(content["chunks.json"])]
            if len(chunks) != manifest["count"]:
                raise ValueError
            for chunk in chunks:
                validate_chunk(chunk)
            if member == "index.faiss":
                raw = content[member]
                dimension = manifest["embedding"]["dimension"]
                count = len(chunks)
                if not (type(dimension) is int and 0 < dimension <= 4096 and 0 < count <= MAX_ROWS
                        and len(raw) == 45 + 4 * dimension * count):
                    raise RagError("index_dimension", "FAISS 索引维度与元数据不一致。")
                faiss = faiss_module()
                header = bytearray(faiss.serialize_index(faiss.IndexFlatIP(dimension)).tobytes())
                struct.pack_into("<Q", header, 8, count)
                struct.pack_into("<Q", header, 37, count * dimension)
                if raw[:45] != header:
                    raise ValueError("unexpected FAISS FlatIP header")
                index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
                return cls(chunks, index.reconstruct_n(0, count), manifest["embedding"], index=index)
            stream = io.BytesIO(content["vectors.npy"])
            version = np.lib.format.read_magic(stream)
            if version != (1, 0):
                raise ValueError
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            if (shape != (len(chunks), manifest["embedding"]["dimension"]) or fortran_order
                    or dtype != np.float32 or len(content["vectors.npy"]) - stream.tell() != np.prod(shape) * 4):
                raise RagError("index_dimension", "索引向量文件的形状与元数据不一致。")
            stream.seek(0)
            return cls(chunks, np.load(stream, allow_pickle=False), manifest["embedding"], legacy=True)
        except FileNotFoundError:
            raise RagError("index_missing", "尚未配置或构建本地 RAG 索引。") from None
        except (BadZipFile, OSError, ValueError, KeyError, TypeError, EOFError, OverflowError, AttributeError, zlib.error):
            raise RagError("index_corrupt", "RAG 索引不可读或完整性检查失败，请重新构建。") from None
