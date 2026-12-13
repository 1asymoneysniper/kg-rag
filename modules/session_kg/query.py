"""Retrieve graph and text independently over the selected session snapshots."""
import json
from contextlib import closing
from types import SimpleNamespace

import networkx as nx
from nano_vectordb import NanoVectorDB

from modules.online_kg.dual import retrieve_and_answer
from modules.online_kg.phase2.search import cosine_vectors, expand_neighbors, rank
from modules.online_kg.phase3.answer import format_context
from modules.rag.documents import RagError
from modules.rag.embedding import LocalEmbedding, EmbeddingConfig
from modules.rag.retriever import KeywordIndex, rrf
from .storage import NetworkXStorage, batch_path


def answer(question, session, batches, *, progress=None, cancelled=None):
    directories = [batch_path(session, batch) for batch in dict.fromkeys(batches)]
    chunks = {}
    with closing(LocalEmbedding(EmbeddingConfig.from_env())) as model:
        for directory in directories:
            records = json.loads((directory / "records.json").read_text())
            if records["embedding"] != model.identity:
                raise RagError("embedding_version", "会话索引与当前向量模型版本不同。")
            chunks.update(records["chunks"])
        vector = cosine_vectors(model.encode_query(question))

        def scores(directory, name, limit):
            db = NanoVectorDB(model.identity["dimension"], storage_file=str(directory / (name + ".json")))
            return {r["__id__"]: float(r["__metrics__"]) for r in db.query(vector, top_k=max(1, limit))}

        def graph_context(query):
            graph = nx.MultiDiGraph()
            similarities = {}
            for directory in directories:
                part = NetworkXStorage(directory).load()
                graph.update(part)
                alias_count = sum(len(json.loads(d["aliases"])) for _, d in part.nodes(data=True))
                if alias_count:
                    similarities.update(scores(directory, "aliases", alias_count))
            nodes = {key: dict(id=key, name=d["name"], kind=d["kind"], aliases=json.loads(d["aliases"]),
                               degree=graph.degree(key)) for key, d in graph.nodes(data=True)}
            hits = rank(query, nodes.values(), similarities, 5)
            explicit = [h for h in hits if h["match"] == "explicit"]
            seeds = ([h for h in explicit if h["kind"] == "EQUN"] or explicit or
                     [h for h in hits if h["cosine"] >= .65])[:3]

            def neighbors(frontier):
                for via in sorted(frontier):
                    incident = [*graph.in_edges(via, data=True), *graph.out_edges(via, data=True)]
                    for h, t, d in sorted(incident, key=lambda e: (e[0], e[1], e[2]["relation"]))[:32]:
                        proof = json.loads(d["evidence"])[0]
                        yield dict(via=via, neighbor=t if via == h else h, head_id=h, tail_id=t,
                                   head=nodes[h]["name"], tail=nodes[t]["name"], relation=d["relation"],
                                   proof=json.dumps(proof))

            edges = expand_neighbors(seeds, model, vector, 2, 3, 12, .65, 6000, neighbors,
                                     lambda ids: {i: chunks[i]["text"] for i in ids})
            return format_context(str(session), dict(subgraph=edges, seed_ids=[s["id"] for s in seeds]),
                                  nodes, chunks, 9000)

        def documents(query):
            dense = {}
            for directory in directories:
                dense.update(scores(directory, "documents", 10))
            ids = list(chunks)
            positions = {key: i for i, key in enumerate(ids)}
            ranked = [(positions[k], v) for k, v in sorted(dense.items(), key=lambda item: -item[1])[:10]]
            keyword = KeywordIndex([SimpleNamespace(text=chunks[k]["text"]) for k in ids])
            sparse = keyword.search(query, set(positions.values()), 10)
            results = []
            for i, _ in rrf((sparse, ranked), 5):
                chunk = chunks[ids[i]]
                results.append(dict(source=json.loads(chunk["source"]), text=chunk["text"]))
            return results

        return retrieve_and_answer(question, graph_context, documents, progress, cancelled)
