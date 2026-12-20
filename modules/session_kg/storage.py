"""Immutable session/batch snapshots, published by a single directory rename."""
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import networkx as nx
from nano_vectordb import NanoVectorDB

from modules.online_kg.phase1.clean import MODEL, clean
from modules.online_kg.phase1.extract import encode, extract
from modules.online_kg.phase1.graph import assemble
from modules.rag.documents import ROOT, RagError, stable_id
from modules.rag.embedding import EmbeddingConfig, LocalEmbedding

from .sections import build_parents

BASE = ROOT / ".rag-index" / "session-kg"


def batch_path(session, batch):
    return BASE / UUID(str(session)).hex / UUID(str(batch)).hex


class NetworkXStorage:
    def __init__(self, directory):
        self.path = directory / "graph.graphml"

    def save(self, snapshot):
        graph = nx.MultiDiGraph()
        for node in snapshot["nodes"]:
            graph.add_node(node["id"], name=node["name"], kind=node["kind"], aliases=encode(node["aliases"]))
        for edge in snapshot["edges"]:
            graph.add_edge(edge["head"], edge["tail"], key=edge["label"], relation=edge["label"],
                           evidence=encode(edge["evidence"]))
        nx.write_graphml(graph, self.path)

    def load(self):
        return nx.read_graphml(self.path, force_multigraph=True)


def save_vectors(directory, name, records, model):
    db = NanoVectorDB(model.identity["dimension"], storage_file=str(directory / (name + ".json")))
    for offset in range(0, len(records), 128):
        group = records[offset:offset + 128]
        vectors = model.encode_documents([text for _, text in group])
        db.upsert([{"__id__": key, "__vector__": vector} for (key, _), vector in zip(group, vectors)])
    db.save()


def build(session, batch, paths, update):
    target = batch_path(session, batch)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as workspace:
        work = Path(workspace)
        update("parsing")
        rows = extract(paths, work, update)
        if not rows:
            raise RagError("empty_document", "文档没有可检索的文本。")
        update("cleaning")
        clean(rows, work)
        update("merging")
        graph = assemble(rows, str(session), str(batch), "cleaned")
        update("validating")
        out = work / "snapshot"
        out.mkdir()
        # Namespace evidence across independently uploaded batches, including identical files.
        chunks = {}
        for row in rows:
            source = row["source"]
            cid = stable_id(graph["scope"], source["chunk_id"])
            chunks[cid] = dict(id=cid, text=row["text"], source=encode(dict(source, batch_id=str(batch), document_id=str(batch),
                knowledge_base_id=str(session), record_id=source["record_key"], chunk_id=cid)))
        for edge in graph["edges"]:
            for proof in edge["evidence"]:
                proof[0] = stable_id(graph["scope"], proof[0])
        update("indexing")
        NetworkXStorage(out).save(graph)
        names = sorted({name for node in graph["nodes"] for name in node["aliases"]})
        with closing(LocalEmbedding(EmbeddingConfig.from_env())) as model:
            save_vectors(out, "documents", [(cid, c["text"]) for cid, c in chunks.items()], model)
            save_vectors(out, "aliases", [(name, name) for name in names], model)
            mentions = [dict(mention, chunk=stable_id(graph["scope"], mention["chunk"]))
                        for mention in graph["mentions"]]
            (out / "records.json").write_text(encode(dict(chunks=chunks, parents=build_parents(chunks), mentions=mentions, embedding=model.identity)))
        out.rename(target)


def document_stats(session, batch):
    records = json.loads((batch_path(session, batch) / "records.json").read_text())
    documents = {}
    for chunk in records["chunks"].values():
        source = json.loads(chunk["source"])
        name = source["source_file"]
        doc = documents.setdefault(name, {"id": source["document_id"], "name": name, "chunks": 0})
        doc["chunks"] += 1
    return list(documents.values())


def viewer(session, batch):
    graph = NetworkXStorage(batch_path(session, batch)).load()
    return dict(nodes=[dict(id=n, name=d["name"], kind=d["kind"]) for n, d in graph.nodes(data=True)],
                edges=[dict(head=h, tail=t, label=d["relation"]) for h, t, d in graph.edges(data=True)])



def export_snapshot(session, batch):
    directory = batch_path(session, batch)
    graph = NetworkXStorage(directory).load()
    records = json.loads((directory / "records.json").read_text())
    chunks = [dict(chunk, source=json.loads(chunk["source"])) for chunk in records["chunks"].values()]
    nodes = [dict(id=node, name=data["name"], kind=data["kind"], aliases=json.loads(data["aliases"]))
             for node, data in graph.nodes(data=True)]
    edges = [dict(head=head, tail=tail, label=data["relation"], evidence=json.loads(data["evidence"]))
             for head, tail, data in graph.edges(data=True)]
    mentions = records.get("mentions")
    if mentions is None:
        # Older snapshots preserve exact endpoint offsets in each edge proof.
        anchors = {(node, chunk, start, end)
                   for edge in edges for chunk, hs, he, ts, te in edge["evidence"]
                   for node, start, end in ((edge["head"], hs, he), (edge["tail"], ts, te))}
        mentions = [dict(node=node, chunk=chunk, start=start, end=end)
                    for node, chunk, start, end in sorted(anchors)]
    return dict(nodes=nodes, edges=edges, chunks=chunks, mentions=mentions, batch=str(batch),
                storage="session", mode=MODEL)



def document_snapshot(session, batch, source_file):
    snapshot = export_snapshot(session, batch)
    chunks = [chunk for chunk in snapshot["chunks"] if chunk["source"].get("source_file") == source_file]
    if not chunks:
        raise FileNotFoundError(source_file)
    chunk_ids = {chunk["id"] for chunk in chunks}
    mentions = [mention for mention in snapshot["mentions"] if mention["chunk"] in chunk_ids]
    edges = []
    for edge in snapshot["edges"]:
        evidence = [proof for proof in edge["evidence"] if proof[0] in chunk_ids]
        if evidence:
            edges.append({**edge, "evidence": evidence})
    node_ids = {mention["node"] for mention in mentions}
    node_ids.update(node for edge in edges for node in (edge["head"], edge["tail"]))
    return {**snapshot, "chunks": chunks, "mentions": mentions, "edges": edges,
            "nodes": [node for node in snapshot["nodes"] if node["id"] in node_ids]}
