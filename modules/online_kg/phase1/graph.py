"""Evidence-linked canonical nodes and scoped Neo4j persistence."""
import json
import re
import unicodedata
from difflib import SequenceMatcher

from modules.data_processing.schema import ENTITY_TYPES, RELATION_TYPES, relation_is_allowed
from modules.rag.documents import TAG_PATTERN, stable_id
from modules.rag.embedding import EmbeddingConfig, LocalEmbedding
from .extract import encode


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).upper().split())


def equipment_contexts(row, triples):
    bindings = {}
    for h, label, t in triples:
        if label != "对应":
            continue
        head, tail = row["entities"][h], row["entities"][t]
        tag = normalized(tail[1])
        if head[0] == "EQU" and tail[0] == "EQUN" and TAG_PATTERN.fullmatch(tag):
            bindings.setdefault(h, set()).add(tag)
    return {i: next(iter(tags)) for i, tags in bindings.items() if len(tags) == 1}


def same_statement(row, triple):
    h, label, t = triple
    head, tail = row["entities"][h], row["entities"][t]
    left, right = sorted((head, tail), key=lambda entity: entity[2])
    between = row["text"][left[3]:right[2]]
    if re.search(r"[。！？!?；;]|(?<!\d)\.(?!\d)", between):
        return False
    if label == "对应" and (len(between.strip()) > 6 or "|" in between):
        return False
    if label == "输入" and re.search(r"排出|流出|抽出|送出|分离出", between):
        return False
    return True


def can_link(a, b, source, target, vectors):
    if a[0] != b[0] or source["document_id"] != target["document_id"]:
        return False
    if source["record_key"] != target["record_key"] and (
            source.get("table_1_based") or target.get("table_1_based") or
            source.get("section") != target.get("section")):
        return False
    x, y = normalized(a[1]), normalized(b[1])
    if a[0] == "EQUN":
        return x == y
    if x in {"其", "它", "该设备", "上述装置", "该装置", "该泵", "该塔"}:
        return True
    qualifiers = r"\d+|[A-Z]+|冷热|上游|下游|进口|出口|危险|[高低升降开关停负正未不无冷热贫富]"
    if re.findall(qualifiers, x) != re.findall(qualifiers, y):
        return False
    if a[0] not in {"EQU", "MAT"}:
        return x == y
    return x == y or (SequenceMatcher(None, x, y).ratio() >= .5 and float(vectors[x] @ vectors[y]) >= .8)


def assemble(rows, session, batch, mode):
    scope = stable_id(session, batch, mode)
    aliases = {(r["source"]["chunk_id"], int(i)): tuple(pair)
               for r in rows for i, pair in r.get("aliases", {}).items()}
    by_chunk = {r["source"]["chunk_id"]: r for r in rows}
    names = sorted({normalized(by_chunk[c]["entities"][i][1])
                    for c, i in (*aliases.keys(), *aliases.values())})
    vectors = {}
    if names:
        model = LocalEmbedding(EmbeddingConfig.from_env())
        try:
            vectors = dict(zip(names, model.encode_documents(names)))
        finally:
            model.close()
    entities, mentions, links, chunks = {}, {}, {}, {}
    contexts = {}
    for row in rows:
        source, text = row["source"], row["text"]
        cid = source["chunk_id"]
        local = {}
        triples = row["triples"] if mode == "candidate" else row.get("verified", [])
        triples = [triple for triple in triples if same_statement(row, triple)]
        equipment = equipment_contexts(row, triples)
        for i, entity in enumerate(row["entities"]):
            kind, name, start, end = entity
            if i in row.get("dropped", []):
                continue
            if kind not in ENTITY_TYPES or not 0 <= start < end <= len(text) or text[start:end] != name:
                raise ValueError("实体原文校验失败")
            key = normalized(name)
            # Location-dependent states must not become global hubs across unrelated rows.
            context = source["record_key"]
            if kind == "EQUN" and TAG_PATTERN.fullmatch(key):
                context = "tag"
            elif i in equipment:
                context = stable_id("equipment", equipment[i])
            elif kind == "MAT" and source.get("process_unit"):
                context = stable_id(source["document_id"], source["process_unit"])
            node_id = stable_id(scope, context, kind, key)
            if ref := aliases.get((cid, i)):
                prior = by_chunk[ref[0]]
                compatible = kind != "EQU" or contexts.get(ref) == equipment.get(i)
                if compatible and ref in mentions and can_link(entity, prior["entities"][ref[1]], source, prior["source"], vectors):
                    node_id = mentions[ref]["node"]
            contexts[cid, i] = equipment.get(i)
            node = entities.setdefault(node_id, dict(id=node_id, name=name, kind=kind, aliases=[]))
            if name not in node["aliases"]:
                node["aliases"].append(name)
            local[i] = node_id
            mentions[cid, i] = dict(node=node_id, chunk=cid, name=name, start=start, end=end)
        if local:
            chunks[cid] = dict(id=cid, text=text, source=source)
        for h, label, t in triples:
            if h not in local or t not in local or local[h] == local[t]:
                continue
            head, tail = local[h], local[t]
            if not relation_is_allowed(label, entities[head]["kind"], entities[tail]["kind"]):
                continue
            edge = links.setdefault((head, label, tail), dict(head=head, label=label, tail=tail, evidence=[]))
            proof = [cid, *row["entities"][h][2:], *row["entities"][t][2:]]
            if proof not in edge["evidence"]:
                edge["evidence"].append(proof)
    return dict(scope=scope, session=session, batch=batch, mode=mode, nodes=list(entities.values()),
                edges=list(links.values()), chunks=list(chunks.values()), mentions=list(mentions.values()))


def publish(db, graph):
    scope = graph["scope"]
    for label in ("OnlineKGEntity", "OnlineKGChunk", "OnlineKGBatch"):
        db.run(f"CREATE CONSTRAINT {label}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.uid IS UNIQUE")
    # One transaction publishes an immutable batch or reuses the same complete snapshot.
    signature = stable_id(graph)
    params = {k: graph[k] for k in ("session", "batch", "scope", "mode", "nodes", "mentions")}
    params["signature"] = signature
    params["chunks"] = [dict(id=c["id"], text=c["text"], source=encode(c["source"]),
                             file=c["source"]["source_file"]) for c in graph["chunks"]]
    query = """
    MERGE (b:OnlineKGBatch {uid:$scope})
    ON CREATE SET b.signature=$signature, b.session_id=$session, b.batch_id=$batch, b.mode=$mode
    WITH b WHERE b.signature=$signature
    CALL (b) {
      UNWIND $nodes AS n
      MERGE (e:OnlineKGEntity {uid:$scope+n.id})
      SET e += n, e.scope=$scope, e.session_id=$session, e.batch_id=$batch
    }
    CALL (b) {
      UNWIND $chunks AS c
      MERGE (p:OnlineKGChunk {uid:$scope+c.id})
      SET p += c, p.scope=$scope
      MERGE (b)-[:HAS_CHUNK]->(p)
    }
    CALL (b) {
      UNWIND $mentions AS m
      MATCH (p:OnlineKGChunk {uid:$scope+m.chunk}), (e:OnlineKGEntity {uid:$scope+m.node})
      MERGE (p)-[:MENTIONS {start:m.start,end:m.end,name:m.name}]->(e)
    }
    """
    for i, label in enumerate(RELATION_TYPES):
        params[f"edges{i}"] = [dict(head=e["head"], tail=e["tail"], evidence=list(map(encode, e["evidence"])))
                               for e in graph["edges"] if e["label"] == label]
        query += f"""
        CALL (b) {{
          UNWIND $edges{i} AS r
          MATCH (h:OnlineKGEntity {{uid:$scope+r.head}}), (t:OnlineKGEntity {{uid:$scope+r.tail}})
          MERGE (h)-[edge:`{label}`]->(t)
          SET edge.evidence=r.evidence, edge.scope=$scope
        }}
        """
    if not db.run(query + " RETURN b.uid AS id", params):
        raise ValueError("批次已存在且内容不同，请使用新的批次号")
    return read_graph(db, scope)


def read_graph(db, scope):
    params = {"scope": scope}
    nodes = db.run("""MATCH (n:OnlineKGEntity {scope:$scope})
                      RETURN n.id AS id,n.name AS name,n.kind AS kind,n.aliases AS aliases""", params)
    edges = db.run("""MATCH (h:OnlineKGEntity {scope:$scope})-[r]->(t:OnlineKGEntity {scope:$scope})
                      WHERE r.scope=$scope RETURN h.id AS head,type(r) AS label,t.id AS tail,r.evidence AS evidence""", params)
    chunks = db.run("""MATCH (p:OnlineKGChunk {scope:$scope})
                       RETURN p.id AS id,p.text AS text,p.source AS source""", params)
    for edge in edges:
        edge["evidence"] = list(map(json.loads, edge["evidence"]))
    for chunk in chunks:
        chunk["source"] = json.loads(chunk["source"])
    mentions = db.run("""MATCH (p:OnlineKGChunk {scope:$scope})-[m:MENTIONS]->(e:OnlineKGEntity {scope:$scope})
                         RETURN p.id AS chunk, e.id AS node, m.name AS name, m.start AS start, m.end AS end""", params)
    return dict(nodes=nodes, edges=edges, chunks=chunks, mentions=mentions)
