"""Milvus storage for versioned RAG collections."""
import json
import os
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from .documents import Chunk, RagError
from .retriever import KeywordIndex, tags
from .vector_store import MAX_ROWS, validate_chunk, validated_vectors

FORMAT = 6
CHUNK_FIELDS = ("chunk_id", "record_key", "document_id", "document_name", "document_type",
                "record_id", "content", "metadata")
SCALARS = {
    "chunk_id": 32, "record_key": 32, "document_id": 128, "document_name": 1024,
    "document_type": 128, "record_id": 512, "content": 4096, "source_kind": 32,
    "source_sha256": 64, "section": 1024, "process_unit": 2048,
    **{f"heading_{level}": 1024 for level in range(1, 7)},
}


def connect(uri, database="default", token=None):
    try:
        from pymilvus import MilvusClient
        from pymilvus.exceptions import MilvusException
    except ImportError:
        raise RagError("milvus_dependency", "请安装 pymilvus。") from None
    try:
        return MilvusClient(uri=uri, db_name=database, token=token or "", timeout=15)
    except (MilvusException, ValueError, OSError):
        raise RagError("milvus_unavailable", "无法连接 Milvus 服务。") from None


def env_connection():
    return (os.getenv("HAZOP_MILVUS_URI", "http://127.0.0.1:19530"),
            os.getenv("HAZOP_MILVUS_DATABASE", "default"),
            os.getenv("HAZOP_MILVUS_TOKEN"))


class MilvusStore:
    format = FORMAT

    def __init__(self, client, collection, chunks, embedding, keyword=None):
        self.client = client
        self.collection = collection
        self.chunks = chunks
        self.embedding = embedding
        self.keyword = keyword or KeywordIndex(chunks)

    @classmethod
    def publish(cls, client, collection, chunks, vectors, embedding):
        from pymilvus import DataType
        from pymilvus.exceptions import MilvusException

        if not 0 < len(chunks) <= MAX_ROWS or len({c.chunk_id for c in chunks}) != len(chunks):
            raise RagError("index_metadata", "片段数量超限、为空或包含重复编号。")
        validated_vectors(vectors, len(chunks), embedding)
        try:
            for chunk in chunks:
                validate_chunk(chunk)
        except (KeyError, TypeError, ValueError):
            raise RagError("index_metadata", "片段来源元数据无效。") from None
        keyword = KeywordIndex(chunks)
        sparse = keyword.document_vectors()
        descriptor = json.dumps({"format": FORMAT, "count": len(chunks), "embedding": embedding},
                                separators=(",", ":"))
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=descriptor)
        schema.add_field("row_id", DataType.INT64, is_primary=True)
        for field, max_length in SCALARS.items():
            schema.add_field(field, DataType.VARCHAR, max_length=max_length)
        schema.add_field("heading_path", DataType.JSON)
        schema.add_field("source_refs", DataType.JSON)
        schema.add_field("equipment_tags", DataType.JSON)
        schema.add_field("metadata", DataType.JSON)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=embedding["dimension"])
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        indexes = client.prepare_index_params()
        indexes.add_index("dense", index_type="FLAT", metric_type="IP")
        indexes.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")

        try:
            if client.has_collection(collection, timeout=15):
                raise RagError("index_exists", "Milvus 集合已存在，请使用新集合名。")
            client.create_collection(collection, schema=schema, consistency_level="Strong", timeout=30)
            for start in range(0, len(chunks), 256):
                rows = []
                for position in range(start, min(start + 256, len(chunks))):
                    chunk = chunks[position]
                    metadata = chunk.metadata
                    fields = asdict(chunk)
                    fields["content"] = fields.pop("text")
                    headings = metadata.get("headings", [])
                    by_level = {entry["level"]: entry["title"] for entry in headings}
                    rows.append({**fields, "row_id": position, "record_id": chunk.record_id or "",
                                 "heading_path": headings,
                                 **{f"heading_{level}": by_level.get(level, "") for level in range(1, 7)},
                                 "source_kind": metadata["source_kind"], "source_sha256": metadata["sha256"],
                                 "section": metadata.get("section") or "", "process_unit": metadata.get("process_unit") or "",
                                 "source_refs": metadata["source_refs"], "equipment_tags": metadata["equipment"],
                                 "dense": vectors[position].tolist(), "sparse": sparse[position]})
                client.insert(collection, rows, timeout=60)
            client.flush(collection, timeout=120)
            client.create_index(collection, indexes, timeout=120)
        except MilvusException as exc:
            raise RagError("milvus_publish", f"Milvus 写入或建索引失败（错误码 {exc.code}）。") from None
        return cls.load(client, collection, embedding)

    @classmethod
    def load(cls, client, collection, embedding=None):
        from pymilvus.exceptions import MilvusException

        try:
            if not client.has_collection(collection, timeout=15):
                raise RagError("index_missing", "Milvus 集合尚未建立。")
            description = client.describe_collection(collection, timeout=15)
            manifest = json.loads(description["description"])
            if manifest["format"] != FORMAT or not 0 < manifest["count"] <= MAX_ROWS:
                raise ValueError
            if embedding is not None and manifest["embedding"] != embedding:
                raise RagError("embedding_version", "Milvus 集合与 Embedding 配置不兼容。")
            client.load_collection(collection, timeout=90)
            rows = cls.read_rows(client, collection, CHUNK_FIELDS)
            if len(rows) != manifest["count"]:
                raise ValueError
            chunks = []
            for position, row in enumerate(rows):
                if row["row_id"] != position:
                    raise ValueError
                fields = {key: row[key] for key in CHUNK_FIELDS}
                fields["text"] = fields.pop("content")
                fields["record_id"] = fields["record_id"] or None
                chunk = Chunk(**fields)
                validate_chunk(chunk)
                chunks.append(chunk)
            if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
                raise ValueError
            return cls(client, collection, chunks, manifest["embedding"])
        except MilvusException as exc:
            raise RagError("milvus_unavailable", f"无法读取 Milvus 集合（错误码 {exc.code}）。") from None
        except (KeyError, ValueError, TypeError):
            raise RagError("index_corrupt", "Milvus 集合格式或写入数量校验失败。") from None

    @staticmethod
    def read_rows(client, collection, fields):
        iterator = client.query_iterator(collection, output_fields=["row_id", *fields], batch_size=256,
                                         consistency_level="Strong", timeout=30)
        rows = []
        try:
            while batch := iterator.next():
                rows.extend(batch)
                if len(rows) > MAX_ROWS:
                    raise RagError("index_metadata", "Milvus 集合超过支持的片段数量。")
        finally:
            iterator.close()
        return sorted(rows, key=lambda row: row["row_id"])

    @property
    def vectors(self):
        from pymilvus.exceptions import MilvusException

        try:
            rows = self.read_rows(self.client, self.collection, ("dense",))
            if [row["row_id"] for row in rows] != list(range(len(self.chunks))):
                raise RagError("index_corrupt", "Milvus 向量编号与片段不一致。")
            return np.asarray([row["dense"] for row in rows], dtype=np.float32)
        except MilvusException:
            raise RagError("milvus_unavailable", "无法读取 Milvus 稠密向量。") from None

    def _search(self, field, vector, candidates, width):
        from pymilvus.exceptions import MilvusException

        if not candidates:
            return []
        if len(candidates) == len(self.chunks):
            filters = [""]
        else:
            filters = [f"row_id in {list(candidates[start:start + 2048])}"
                       for start in range(0, len(candidates), 2048)]
        hits = []
        try:
            for expression in filters:
                result, = self.client.search(self.collection, data=[vector], anns_field=field, filter=expression,
                                             limit=width, search_params={"metric_type": "IP", "params": {}},
                                             consistency_level="Strong", timeout=15)
                hits.extend((hit["row_id"] if "row_id" in hit else hit["id"], float(hit["distance"])) for hit in result)
        except MilvusException as exc:
            raise RagError("milvus_search", f"Milvus 检索失败（错误码 {exc.code}）。") from None
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))[:width]

    def search(self, vector, candidates, width):
        vector = np.asarray(vector, dtype=np.float32)
        validated_vectors(vector.reshape(1, -1), 1, self.embedding)
        return self._search("dense", vector.tolist(), candidates, width)

    def search_keyword(self, query, candidates, width):
        vector = self.keyword.query_vector(query)
        if not vector:
            return []
        query_tags = tags(query)
        groups = defaultdict(list)
        for position in candidates:
            groups[len(query_tags & self.keyword.tags[position])].append(position)
        result = []
        for priority in sorted(groups, reverse=True):
            result.extend(self._search("sparse", vector, groups[priority], width - len(result)))
            if len(result) >= width:
                break
        return result
