import json
from pathlib import Path

from .models import Document, Entity, Relation


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return parse_jsonl(stream)


def parse_jsonl(lines):
    return [json.loads(line) for line in lines if line.strip()]


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def sentence_offsets(sentences):
    offsets = []
    cursor = 0
    for sentence in sentences:
        offsets.append((cursor, cursor + len(sentence) - 1))
        cursor += len(sentence)
    return offsets


def sentence_for_position(position, sentences):
    for sentence_id, (start, end) in enumerate(sentence_offsets(sentences)):
        if start <= position <= end:
            return sentence_id
    raise ValueError(f"position {position} is outside the document")


def document_from_dict(raw):
    sentences = [list(sentence) for sentence in raw["sentences"]]

    def entities(field):
        result = []
        for sentence_id, values in enumerate(raw.get(field, [[] for _ in sentences])):
            for value in values:
                if isinstance(value, dict):
                    result.append(Entity(
                        int(value["start"]), int(value["end"]), str(value["label"]),
                        sentence_id, float(value["score"]) if "score" in value else None,
                    ))
                else:
                    result.append(Entity(
                        int(value[0]), int(value[1]), str(value[2]), sentence_id,
                        float(value[3]) if len(value) > 3 else None,
                    ))
        return result

    def relations(field):
        result = []
        for sentence_id, values in enumerate(raw.get(field, [[] for _ in sentences])):
            for value in values:
                result.append(Relation(
                    int(value[0]), int(value[1]), int(value[2]), int(value[3]),
                    str(value[4]), sentence_id,
                ))
        return result

    known = {"doc_key", "sentences", "ner", "relations", "predicted_ner", "predicted_relations"}
    return Document(
        doc_key=str(raw["doc_key"]),
        sentences=sentences,
        entities=entities("ner"),
        relations=relations("relations"),
        predicted_entities=entities("predicted_ner"),
        predicted_relations=relations("predicted_relations"),
        metadata={key: value for key, value in raw.items() if key not in known},
    )


def document_to_dict(document):
    result = dict(document.metadata)
    result.update({"doc_key": document.doc_key, "sentences": document.sentences})
    for field, values in (
        ("ner", document.entities),
        ("predicted_ner", document.predicted_entities),
    ):
        grouped = [[] for _ in document.sentences]
        for value in values:
            grouped[value.sentence_id].append(value.as_list())
        result[field] = grouped
    for field, values in (
        ("relations", document.relations),
        ("predicted_relations", document.predicted_relations),
    ):
        grouped = [[] for _ in document.sentences]
        for value in values:
            grouped[value.sentence_id].append(value.as_list())
        result[field] = grouped
    return result
