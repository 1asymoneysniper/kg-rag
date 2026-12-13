"""Link a question to scoped Neo4j entities using names, aliases and dense vectors."""
import argparse
import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from dotenv import load_dotenv

from modules.data_processing.schema import ENTITY_TYPES
from modules.rag.documents import ROOT, stable_id
from modules.rag.embedding import EmbeddingConfig, LocalEmbedding
from ..phase1.database import database
from ..phase1.graph import normalized


TAG = re.compile(r"(?<![A-Z0-9-])[A-Z]{1,8}-?\d+[A-Z0-9]*(?:-[A-Z0-9]+)*(?![A-Z0-9-])", re.I)


def cosine_vectors(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def load_vectors(names, cache, model):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (stable_id("entity-link-v1", names, model.identity) + ".npy")
    if path.is_file():
        values = np.load(path, allow_pickle=False)
        if values.shape == (len(names), model.identity["dimension"]) and np.isfinite(values).all():
            return values
    values = cosine_vectors(model.encode_documents(names))
    with NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(stream.name, path)
    return values


def rank(query, nodes, scores, limit):
    text = normalized(query)
    tags = set(TAG.findall(unicodedata.normalize("NFKC", query).upper()))
    compact_tags = {tag.replace("-", "") for tag in tags}
    query_pairs = set(zip(text, text[1:]))
    cold = "低温" in text or "冷" in text
    hot = "高温" in text or "热" in text
    hits = []
    for node in nodes:
        best = None
        for alias in set([node["name"], *node["aliases"]]):
            key = normalized(alias)
            if node["kind"] == "EQUN" and tags:
                if key.replace("-", "") not in compact_tags:
                    continue
                priority = 4 if key in tags else 3
            else:
                priority = 2 if key == text else int(len(key) >= 2 and key in text and not TAG.fullmatch(key))
            if not priority and ((cold and not hot and "热" in key) or (hot and not cold and "冷" in key)):
                continue
            score = float(scores[alias])
            if tags and priority == 0:
                continue
            pairs = set(zip(key, key[1:]))
            overlap = len(pairs & query_pairs) / max(1, len(pairs | query_pairs))
            if (cold and "冷" in key) or (hot and "热" in key):
                overlap += .25
            candidate = (priority, len(key) if priority else 0, score + 0.2 * overlap, score, alias)
            if best is None or candidate > best:
                best = candidate
        if best is not None:
            hits.append((best, node))
    hits.sort(key=lambda hit: (-hit[0][0], -hit[0][1], -hit[0][2], -hit[1].get("degree", 0), hit[1]["id"]))
    return [dict(**node, matched_alias=alias, match="explicit" if priority else "vector",
                 cosine=round(score, 5)) for (priority, _, _, score, alias), node in hits[:limit]]


def expand(db, scope, seeds, model, query_vector, hops, fanout, max_edges, min_score, budget):
    def neighbors(ids):
        return db.run("""UNWIND $ids AS id
            MATCH (n:OnlineKGEntity {scope:$scope,id:id})
            CALL (n) {
              MATCH (n)-[r]-(m:OnlineKGEntity {scope:$scope})
              WHERE r.scope=$scope
              RETURN r,m ORDER BY size(r.evidence) DESC,type(r),m.id LIMIT 32
            }
            RETURN id AS via, m.id AS neighbor, startNode(r).id AS head_id,
                   endNode(r).id AS tail_id, startNode(r).name AS head, type(r) AS relation,
                   endNode(r).name AS tail, r.evidence[0] AS proof""",
                            {"scope": scope, "ids": sorted(ids)})

    def chunk_texts(ids):
        chunks = db.run("""UNWIND $chunks AS id MATCH (c:OnlineKGChunk {scope:$scope,id:id})
                           RETURN c.id AS id,c.text AS text""", {"scope": scope, "chunks": ids})
        return {c["id"]: c["text"] for c in chunks}

    return expand_neighbors(seeds, model, query_vector, hops, fanout, max_edges, min_score, budget, neighbors, chunk_texts)


def expand_neighbors(seeds, model, query_vector, hops, fanout, max_edges, min_score, budget, neighbors, chunk_texts):
    frontier = {seed["id"] for seed in seeds}
    visited = set(frontier)
    used = set()
    subgraph = []
    for depth in range(1, hops + 1):
        if not frontier:
            break
        # Each frontier node has its own candidate cap before text embedding.
        candidates = neighbors(frontier)
        edges = []
        for edge in candidates:
            key = (edge["head_id"], edge["relation"], edge["tail_id"])
            if key in used or edge["neighbor"] in visited and depth > 1:
                continue
            edge["proof"] = json.loads(edge["proof"])
            edges.append(edge)
        if not edges:
            break
        chunk_ids = sorted({e["proof"][0] for e in edges})
        texts = chunk_texts(chunk_ids)
        descriptions = []
        for edge in edges:
            cid, hs, he, ts, te = edge["proof"]
            excerpt = texts[cid][max(0,min(hs,ts)-8):max(he,te)+8]
            edge["excerpt"] = excerpt
            descriptions.append(f"{edge['head']} {edge['relation']} {edge['tail']}。{excerpt}")
        scores = cosine_vectors(model.encode_documents(descriptions)) @ query_vector
        frontier = set()
        counts = {}
        for index in np.argsort(-scores, kind="stable"):
            edge = edges[index]
            parent = edge["via"]
            key = (edge["head_id"], edge["relation"], edge["tail_id"])
            if scores[index] < min_score or counts.get(parent, 0) >= fanout or key in used:
                continue
            edge.update(hop=depth, cosine=round(float(scores[index]), 5))
            proposed = [*subgraph, edge]
            if len(json.dumps(proposed, ensure_ascii=False).encode("utf-8")) > budget:
                continue
            subgraph.append(edge)
            used.add(key)
            counts[parent] = counts.get(parent, 0) + 1
            if edge["neighbor"] not in visited:
                frontier.add(edge["neighbor"])
            if len(subgraph) == max_edges:
                return subgraph
        visited.update(frontier)
    return subgraph


def search(db, scope, query, *, limit=5, kind=None, hops=2, fanout=3, max_edges=12,
           min_score=.65, budget=6000):
    if not query.strip() or not 1 <= limit <= 50 or kind is not None and kind not in ENTITY_TYPES:
        raise ValueError("请提供有效问题、实体类型和 1 至 50 之间的 top-k")
    if hops not in (0, 1, 2) or not 1 <= fanout <= 8 or not 1 <= max_edges <= 50:
        raise ValueError("hops 应为 0–2，fanout 为 1–8，max_edges 为 1–50")
    if not -1 <= min_score <= 1 or budget < 2:
        raise ValueError("无效的相似度阈值或上下文预算")
    nodes = db.run("""MATCH (n:OnlineKGEntity {scope:$scope})
        WHERE $kind IS NULL OR n.kind=$kind
        RETURN n.id AS id,n.name AS name,n.kind AS kind,n.aliases AS aliases,
               COUNT { (n)-[]-(:OnlineKGEntity) } AS degree""",
                   {"scope": scope, "kind": kind})
    if not nodes:
        return {"candidates": [], "seed_ids": [], "subgraph": []}
    names = sorted({s for n in nodes for s in [n["name"], *n["aliases"]]})
    model = LocalEmbedding(EmbeddingConfig.from_env())
    try:
        vectors = load_vectors(names, ROOT / ".rag-index/online-kg/entity-vectors", model)
        query_vector = cosine_vectors(model.encode_query(query.strip()))
        hits = rank(query, nodes, dict(zip(names, vectors @ query_vector)), limit)
        explicit = [n for n in hits if n["match"] == "explicit"]
        literal_tags = [n for n in explicit if n["kind"] == "EQUN" and normalized(n["matched_alias"]) in TAG.findall(unicodedata.normalize("NFKC", query).upper())]
        seeds = literal_tags or explicit or [n for n in hits if n["cosine"] >= min_score]
        edges = expand(db, scope, seeds[:3], model, query_vector, hops, fanout, max_edges, min_score, budget)
        return {"candidates": hits, "seed_ids": [n["id"] for n in seeds[:3]], "subgraph": edges}
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="一个或多个独立问题")
    parser.add_argument("--scope", required=True, help="构图输出的范围标识")
    parser.add_argument("--kind", choices=ENTITY_TYPES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--hops", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--fanout", type=int, default=3)
    parser.add_argument("--max-edges", type=int, default=12)
    parser.add_argument("--min-score", type=float, default=.65)
    parser.add_argument("--context-bytes", type=int, default=6000)
    parser.add_argument("--embedded", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{32}", args.scope):
        parser.error("scope 应为 32 位十六进制标识")
    load_dotenv(ROOT / ".env")
    cache = ROOT / ".rag-index/online-kg" / args.scope
    if args.embedded and not (cache / "neo4j/data/databases/neo4j").is_dir():
        parser.error("未找到该批次的嵌入式数据库")
    with database(cache, args.embedded) as db:
        for query in args.query:
            hits = search(db, args.scope, query, limit=args.top_k, kind=args.kind, hops=args.hops,
                          fanout=args.fanout, max_edges=args.max_edges, min_score=args.min_score, budget=args.context_bytes)
            print(json.dumps(dict(query=query, scope=args.scope, **hits), ensure_ascii=False))


if __name__ == "__main__":
    main()
