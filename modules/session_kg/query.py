"""Retrieve graph and text independently over the selected session snapshots."""

import json
from contextlib import closing, contextmanager

import networkx as nx
from nano_vectordb import NanoVectorDB

from modules.online_kg.phase2.search import cosine_vectors, expand_neighbors, rank
from modules.online_kg.phase3.answer import format_context
from modules.rag.documents import RagError
from modules.rag.embedding import EmbeddingConfig, LocalEmbedding

from .sections import build_parents, retrieve
from .storage import NetworkXStorage, batch_path


@contextmanager
def retrieval(question, session, batches):
    directories = [batch_path(session, batch) for batch in dict.fromkeys(batches)]
    chunks = {}
    parents = []
    with closing(LocalEmbedding(EmbeddingConfig.from_env())) as model:
        for directory in directories:
            records = json.loads((directory / "records.json").read_text())
            if records["embedding"] != model.identity:
                raise RagError("embedding_version", "会话索引与当前向量模型版本不同。")
            chunks.update(records["chunks"])
            parents.extend(records["parents"] if "parents" in records else build_parents(records["chunks"]))
        vector = cosine_vectors(model.encode_query(question))

        def scores(directory, name, limit):
            db = NanoVectorDB(model.identity["dimension"], storage_file=str(directory / (name + ".json")))
            return {r["__id__"]: float(r["__metrics__"]) for r in db.query(vector, top_k=max(1, limit))}

        def link(query):
            graph = nx.MultiDiGraph()
            similarities = {}
            for directory in directories:
                part = NetworkXStorage(directory).load()
                graph.update(part)
                alias_count = sum(len(json.loads(d["aliases"])) for _, d in part.nodes(data=True))
                if alias_count:
                    similarities.update(scores(directory, "aliases", alias_count))
            nodes = {
                key: dict(
                    id=key,
                    name=d["name"],
                    kind=d["kind"],
                    aliases=json.loads(d["aliases"]),
                    degree=graph.degree(key),
                )
                for key, d in graph.nodes(data=True)
            }
            hits = rank(query, nodes.values(), similarities, 5)
            explicit = [h for h in hits if h["match"] == "explicit"]
            seeds = (
                [h for h in explicit if h["kind"] == "EQUN"]
                or explicit
                or [h for h in hits if h["cosine"] >= 0.65]
            )[:3]

            return graph, nodes, seeds

        def graph_context(linked, relation=None, direction=None):
            graph, nodes, seeds = linked

            def neighbors(frontier):
                for via in sorted(frontier):
                    incident = []
                    for incoming, links in [(True, graph.in_edges), (False, graph.out_edges)]:
                        for h, t, d in links(via, data=True):
                            if relation and d["relation"] not in (relation, "对应", "达到"):
                                continue
                            if relation == d["relation"] and incoming != (direction == "incoming"):
                                continue
                            incident.append((h, t, d))
                    for h, t, d in sorted(incident, key=lambda e: (e[0], e[1], e[2]["relation"]))[:32]:
                        proof = json.loads(d["evidence"])[0]
                        yield dict(
                            via=via,
                            neighbor=t if via == h else h,
                            head_id=h,
                            tail_id=t,
                            head=nodes[h]["name"],
                            tail=nodes[t]["name"],
                            relation=d["relation"],
                            proof=json.dumps(proof),
                        )

            edges = expand_neighbors(
                seeds,
                model,
                vector,
                2,
                3,
                12,
                0.65,
                6000,
                neighbors,
                lambda ids: {i: chunks[i]["text"] for i in ids},
            )
            return format_context(
                str(session), dict(subgraph=edges, seed_ids=[s["id"] for s in seeds]), nodes, chunks, 9000
            )

        def documents(query):
            dense = {}
            for directory in directories:
                dense.update(scores(directory, "documents", 30))
            return retrieve(query, chunks, parents, dense)

        yield link, graph_context, documents
