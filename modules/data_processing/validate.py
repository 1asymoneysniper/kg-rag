#!/usr/bin/env python3
import argparse
import json

from .io import document_from_dict, read_jsonl, sentence_offsets
from .schema import ENTITY_TYPES, RELATION_TYPES


def validate_document(document):
    errors = []
    offsets = sentence_offsets(document.sentences)
    for field, entities in (("ner", document.entities), ("predicted_ner", document.predicted_entities)):
        seen = set()
        for entity in entities:
            key = (entity.start, entity.end, entity.label)
            if key in seen:
                errors.append(f"{field}: duplicate entity {key}")
            seen.add(key)
            if entity.label not in ENTITY_TYPES:
                errors.append(f"{field}: unknown entity type {entity.label}")
            if entity.start > entity.end:
                errors.append(f"{field}: reversed span {key}")
            start, end = offsets[entity.sentence_id]
            if entity.start < start or entity.end > end:
                errors.append(f"{field}: span outside sentence {key}")
    for field, relations in (("relations", document.relations), ("predicted_relations", document.predicted_relations)):
        for relation in relations:
            if relation.label not in RELATION_TYPES:
                errors.append(f"{field}: unknown relation type {relation.label}")
            start, end = offsets[relation.sentence_id]
            if not (start <= relation.head_start <= relation.head_end <= end):
                errors.append(f"{field}: invalid head span {relation}")
            if not (start <= relation.tail_start <= relation.tail_end <= end):
                errors.append(f"{field}: invalid tail span {relation}")
    return errors


def validate_jsonl(path):
    records = read_jsonl(path)
    seen = set()
    errors = []
    counts = {"documents": len(records), "entities": 0, "relations": 0}
    for raw in records:
        document = document_from_dict(raw)
        if document.doc_key in seen:
            errors.append(f"{document.doc_key}: duplicate doc_key")
        seen.add(document.doc_key)
        counts["entities"] += len(document.entities)
        counts["relations"] += len(document.relations)
        errors.extend(f"{document.doc_key}: {error}" for error in validate_document(document))
    return counts, errors


def main():
    parser = argparse.ArgumentParser(description="Validate HAZOP PURE-style JSONL")
    parser.add_argument("path")
    parser.add_argument("--expect-test", action="store_true")
    args = parser.parse_args()
    counts, errors = validate_jsonl(args.path)
    if args.expect_test:
        expected = {"documents": 116, "entities": 834, "relations": 530}
        for key, value in expected.items():
            if counts[key] != value:
                errors.append(f"expected {key}={value}, got {counts[key]}")
    print(json.dumps({"counts": counts, "errors": errors}, ensure_ascii=False, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
