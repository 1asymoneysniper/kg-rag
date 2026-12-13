"""Build and inspect a local retrieval index."""
import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
from dotenv import load_dotenv

from .documents import IMPORT_FORMATS, ROOT, RagError, chunk_records, load_corpus, load_document, sha, stable_id
from .dashscope import DashScopeEmbedding
from .mineru import mineru_records
from .milvus_store import MilvusStore, connect, env_connection
from .vector_store import VectorStore


def import_records(paths, base):
    base_chunks = base.chunks if base else ()
    hashes = {chunk.metadata["sha256"] for chunk in base_chunks}
    document_ids = {chunk.document_id for chunk in base_chunks}
    loader = partial(mineru_records, preserve_kg_anchors=False)
    for path in paths:
        if path.suffix.lower() not in IMPORT_FORMATS:
            raise RagError("document_format", f"不支持的导入格式（{path.suffix}）。")
        document_id = "import-" + stable_id(path.name, str(path.resolve()))
        if document_id in document_ids:
            raise RagError("duplicate_document", f"索引或导入批次已有该文档（{path.name}）。")
        records = load_document(path, document_id, "imported_document", complex_loader=loader)
        if records[0].sha256 in hashes:
            raise RagError("duplicate_document", f"索引或导入批次已有该文档（{path.name}）。")
        hashes.add(records[0].sha256)
        document_ids.add(document_id)
        yield from records


def report(store, *, path=None):
    detail = {"format": store.format, "chunks": len(store.chunks),
              "embedding": {key: store.embedding[key] for key in ("model", "version", "dimension")},
              "mapped_records": len({ref for chunk in store.chunks for ref in chunk.metadata["source_refs"]})}
    if path:
        detail["bytes"] = path.stat().st_size
    else:
        detail["collection"] = store.collection
    print(json.dumps(detail))


def main():
    parser = argparse.ArgumentParser(description="HydroSafe 本地 RAG 索引")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "status", "migrate"):
        subparser = commands.add_parser(name)
        if name == "migrate":
            subparser.add_argument("--index", type=Path, required=True, help="待迁移的现有索引文件")
            subparser.add_argument("--collection", required=True, help="新的 Milvus 集合")
            subparser.add_argument("--refresh-headings", action="store_true", help="重新解析清单原文，补齐已有片段的标题层级")
        else:
            target = subparser.add_mutually_exclusive_group(required=True)
            target.add_argument("--index", type=Path)
            target.add_argument("--collection")
        if name == "build":
            subparser.add_argument("--include-dataset", action="store_true")
            subparser.add_argument("--document", type=Path, action="append", default=[],
                                   help="导入 PDF、Word、Excel、Markdown、TXT 或 CSV，可重复传入")
            base_target = subparser.add_mutually_exclusive_group()
            base_target.add_argument("--base-index", type=Path, help="复用已有索引文件")
            base_target.add_argument("--base-collection", help="复用已有 Milvus 集合")
            subparser.add_argument("--chunk-size", type=int, default=384)
            subparser.add_argument("--overlap", type=int, default=48)
    args = parser.parse_args()
    try:
        load_dotenv(ROOT / ".env", interpolate=False)
        client = connect(*env_connection()) if args.collection or getattr(args, "base_collection", None) else None
        if args.command == "migrate":
            old = VectorStore.load(args.index, DashScopeEmbedding.identity)
            chunks = old.chunks
            if args.refresh_headings:
                headings = {(record.record_key, sha(record.text)): record.headings
                            for record in load_corpus(complex_loader=mineru_records) if record.headings}
                chunks = [
                    replace(chunk, metadata={**chunk.metadata, "headings": [
                        {"level": level, "title": title}
                        for level, title in headings[(chunk.record_key, chunk.metadata["content_hash"])]
                    ]}) if (chunk.record_key, chunk.metadata["content_hash"]) in headings else chunk
                    for chunk in chunks
                ]
            report(MilvusStore.publish(client, args.collection, chunks, old.vectors, old.embedding))
            return 0
        if args.command == "build":
            if args.index and args.index.exists():
                raise RagError("index_exists", "目标索引已存在，请为新版本选择新文件。")
            if (args.base_index or args.base_collection) and not args.document:
                raise RagError("document_required", "复用基准索引需要至少一个 --document。")
            if args.document and args.include_dataset:
                raise RagError("document_options", "显式导入文件时请通过 --base-index 复用包含训练数据的索引。")
            started = monotonic()
            embedder = DashScopeEmbedding()
            base = None
            if args.base_index:
                base = VectorStore.load(args.base_index, embedder.identity)
            if args.base_collection:
                base = MilvusStore.load(client, args.base_collection, embedder.identity)
            if args.document:
                records = import_records(args.document, base)
            else:
                records = load_corpus(include_dataset=args.include_dataset, complex_loader=mineru_records)
            chunks = list(chunk_records(records, args.chunk_size, args.overlap))
            parse_seconds = monotonic() - started
            print(f"文档解析完成，开始编码 {len(chunks)} 个片段。", file=sys.stderr, flush=True)
            if args.collection:
                vectors = embedder.encode_documents([chunk.text for chunk in chunks])
                if base:
                    chunks, vectors = base.chunks + chunks, np.concatenate((base.vectors, vectors))
                store = MilvusStore.publish(client, args.collection, chunks, vectors, embedder.identity)
            else:
                store = VectorStore.build(chunks, embedder)
                if base:
                    store = VectorStore(base.chunks + store.chunks, np.concatenate((base.vectors, store.vectors)),
                                        store.embedding)
                store.save(args.index)
            print(json.dumps({"parse_seconds": round(parse_seconds, 3),
                              "build_seconds": round(monotonic() - started - parse_seconds, 3)}))
        if args.command == "status":
            store = MilvusStore.load(client, args.collection) if args.collection else VectorStore.load(args.index)
        report(store, path=args.index)
    except RagError as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
