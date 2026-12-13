#!/usr/bin/env python3
"""Minimal Neo4j HTTP Transaction API client using only the standard library."""

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


class Neo4jQueryError(RuntimeError):
    pass


class Neo4jQueryClient:
    def __init__(self, endpoint, username="neo4j", password=None):
        self.endpoint = endpoint
        self.username = username
        self.password = password

    @classmethod
    def from_config(cls, path=None):
        config_path = Path(path or Path(__file__).with_name("config.json"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        username = os.environ.get(config.get("username_env", "NEO4J_USERNAME"), "neo4j")
        password = os.environ.get(config.get("password_env", "NEO4J_PASSWORD"))
        return cls(config["http_endpoint"], username, password)

    def run(self, statement, parameters=None):
        body = json.dumps({
            "statements": [{
                "statement": statement,
                "parameters": parameters or {},
                "resultDataContents": ["row"],
            }]
        }).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        if self.password is not None:
            token = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
            request.add_header("Authorization", f"Basic {token}")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            raise Neo4jQueryError(error.read().decode("utf-8")) from error
        if payload.get("errors"):
            raise Neo4jQueryError(json.dumps(payload["errors"], ensure_ascii=False))
        result = payload["results"][0]
        columns = result["columns"]
        return [dict(zip(columns, item["row"])) for item in result["data"]]

    def find_entity(self, name, limit=20):
        return self.run(
            "MATCH (n:CanonicalEntity) WHERE n.canonical_name CONTAINS $name "
            "OPTIONAL MATCH (m:EntityMention)-[:MENTION_OF]->(n) "
            "RETURN n.canonical_id AS id, n.canonical_name AS name, "
            "n.entity_type AS entity_type, n.mention_count AS mention_count, "
            "collect(DISTINCT m.doc_key) AS doc_keys LIMIT $limit",
            {"name": name, "limit": limit},
        )

    def find_relations(self, name, limit=50):
        return self.run(
            "MATCH (h:CanonicalEntity)-[r]->(t:CanonicalEntity) "
            "WHERE h.canonical_name CONTAINS $name OR t.canonical_name CONTAINS $name "
            "RETURN h.canonical_name AS head, type(r) AS relation, "
            "t.canonical_name AS tail, r.source_refs AS source_refs LIMIT $limit",
            {"name": name, "limit": limit},
        )

    def find_hazard_paths(self, name=None, limit=20, *, start=None, end=None, doc_key=None,
                          with_provenance=False):
        """Follow directed mention edges sharing one record and sentence."""
        provenance = """
                   , [r IN relationships(p) | {
                       doc_key:r.doc_key, sentence_id:r.sentence_id,
                       head_start:r.head_start, head_end:r.head_end,
                       tail_start:r.tail_start, tail_end:r.tail_end,
                       mentions_match:[r.head_start,r.head_end,r.tail_start,r.tail_end] =
                           [startNode(r).start,startNode(r).end,endNode(r).start,endNode(r).end]
                   }] AS edge_provenance
        """ if with_provenance else ""
        return self.run(
            """
            MATCH p=(h:EntityMention)-[:导致*1..4]->(t:EntityMention)
            MATCH (h)-[:MENTION_OF]->(hc:CanonicalEntity)
            MATCH (t)-[:MENTION_OF]->(tc:CanonicalEntity)
            WHERE ($start IS NULL OR hc.canonical_name CONTAINS $start)
              AND ($end IS NULL OR tc.canonical_name CONTAINS $end)
              AND ($name IS NULL OR hc.canonical_name CONTAINS $name
                                 OR tc.canonical_name CONTAINS $name)
              AND ($doc_key IS NULL OR h.doc_key = $doc_key)
              AND all(n IN nodes(p) WHERE n.doc_key = h.doc_key AND n.sentence_id = h.sentence_id)
              AND all(r IN relationships(p) WHERE r.doc_key = h.doc_key AND r.sentence_id = h.sentence_id)
            RETURN h.doc_key AS doc_key, h.sentence_id AS sentence_id,
                   [n IN nodes(p) | n.name] AS nodes,
                   [r IN relationships(p) | type(r)] AS relations,
                   [r IN relationships(p) | r.edge_id] AS edge_ids
            """ + provenance + " LIMIT $limit",
            dict(name=name, start=start, end=end, doc_key=doc_key, limit=limit),
        )

    def find_protection_measures(self, state, limit=20, *, doc_key=None):
        source_scope = (
            "AND any(ref IN split(coalesce(r.source_refs, ''), ';') WHERE split(ref, '|')[0] = $doc_key) "
            if doc_key is not None else ""
        )
        parameters = {"state": state, "limit": limit}
        if doc_key is not None:
            parameters["doc_key"] = doc_key
        return self.run(
            "MATCH (a:CanonicalEntity)-[r:保护]->(s:CanonicalEntity) "
            "WHERE s.canonical_name CONTAINS $state "
            + source_scope + "RETURN a.canonical_name AS action, s.canonical_name AS protected_state, "
            "r.source_refs AS source_refs LIMIT $limit",
            parameters,
        )

    def find_equipment_states(self, name, limit=20):
        return self.run(
            "MATCH (e:CanonicalEntity)-[r:达到]->(s:CanonicalEntity) "
            "WHERE e.entity_type IN ['EQU','EQUN'] AND s.entity_type = 'SAT' "
            "AND e.canonical_name CONTAINS $name "
            "RETURN e.canonical_name AS equipment, s.canonical_name AS state, "
            "type(r) AS relation, r.source_refs AS source_refs LIMIT $limit",
            {"name": name, "limit": limit},
        )

    def stage_review(self, review_id, text, extraction):
        rows = self.run(
            "MERGE (n:HazopReview {review_id: $review_id}) "
            "ON CREATE SET n.status = 'pending', n.doc_key = $doc_key, "
            "n.text = $text, n.extraction_json = $extraction, n.created_at = datetime() "
            "RETURN n.review_id AS review_id, n.status AS status, n.doc_key AS doc_key",
            {"review_id": review_id, "doc_key": extraction["doc_key"], "text": text,
             "extraction": json.dumps(extraction, ensure_ascii=False)},
        )
        return rows[0]

    def get_record_source(self, doc_key):
        return self.run(
            "MATCH (r:HazopRecord {doc_key: $doc_key}) RETURN r",
            {"doc_key": doc_key},
        )


def main():
    parser = argparse.ArgumentParser(description="Query the local acr-hazop Neo4j database")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--cypher")
    parser.add_argument("--parameters", default="{}")
    parser.add_argument("--entity")
    parser.add_argument("--relations")
    parser.add_argument("--hazard-paths")
    parser.add_argument("--protection")
    parser.add_argument("--source")
    args = parser.parse_args()
    client = Neo4jQueryClient.from_config(args.config)
    if args.cypher:
        result = client.run(args.cypher, json.loads(args.parameters))
    elif args.entity:
        result = client.find_entity(args.entity)
    elif args.relations:
        result = client.find_relations(args.relations)
    elif args.hazard_paths:
        result = client.find_hazard_paths(args.hazard_paths)
    elif args.protection:
        result = client.find_protection_measures(args.protection)
    elif args.source:
        result = client.get_record_source(args.source)
    else:
        parser.error("choose a query option")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
