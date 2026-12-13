import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .schema import ENTITY_TO_ID, RELATION_TO_ID, allowed_labels


@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    label: str
    sentence_id: int
    score: float = 0.0
    reliability: float = 1.0

    @property
    def key(self):
        return self.start, self.end, self.label


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sentence_offsets(sentences):
    offsets, cursor = [], 0
    for sentence in sentences:
        offsets.append((cursor, cursor + len(sentence) - 1))
        cursor += len(sentence)
    return offsets


def sentence_id(position, offsets):
    for index, (start, end) in enumerate(offsets):
        if start <= position <= end:
            return index
    raise ValueError(f"token position {position} is outside the document")


def flatten_spans(document, span_source):
    offsets = sentence_offsets(document["sentences"])
    if span_source not in {"gold", "predicted", "union"}:
        raise ValueError(f"unsupported span source: {span_source}")
    gold_keys = {
        (int(raw[0]), int(raw[1]), str(raw[2]))
        for sentence in document["ner"] for raw in sentence
    }
    fields = ["ner"] if span_source == "gold" else ["predicted_ner"]
    if span_source == "union":
        fields = ["ner", "predicted_ner"]
    by_key = {}
    for field in fields:
        if field not in document:
            raise KeyError(f"{document.get('doc_key')} has no {field} field")
        for raw in (item for sentence in document[field] for item in sentence):
            if isinstance(raw, dict):
                start, end, label = raw["start"], raw["end"], raw["label"]
                score = float(raw.get("score", 0.0))
            else:
                start, end, label = raw[:3]
                score = float(raw[3]) if len(raw) > 3 else 0.0
            key = (int(start), int(end), str(label))
            entity = Entity(
                key[0], key[1], key[2], sentence_id(key[0], offsets), score,
                1.0 if key in gold_keys else 0.0,
            )
            previous = by_key.get(key)
            if previous is None or entity.score > previous.score:
                by_key[key] = entity
    # SBCHA output is score ordered. Canonicalization makes candidate indices
    # deterministic without changing the document-level token coordinates.
    return sorted(by_key.values(), key=lambda x: (x.start, x.end, x.label))


def gold_relations(document):
    result = {}
    for sentence in document["relations"]:
        for hs, he, ts, te, label in sentence:
            key = (int(hs), int(he), int(ts), int(te))
            if key in result and result[key] != label:
                raise ValueError(f"multi-label relation pair is unsupported: {key}")
            result[key] = label
    return result


def generate_candidates(entities, relations, use_constraints=True):
    candidates = []
    for head_index, head in enumerate(entities):
        for tail_index, tail in enumerate(entities):
            if head_index == tail_index:
                continue
            # RE-HOC is intentionally a sentence-level relation extractor.
            if head.sentence_id != tail.sentence_id:
                continue
            possible = allowed_labels(head.label, tail.label)
            if use_constraints and len(possible) == 1:
                continue
            relation = "无关系"
            if head.reliability == 1.0 and tail.reliability == 1.0:
                relation = relations.get((head.start, head.end, tail.start, tail.end), "无关系")
            if use_constraints and relation not in possible:
                raise ValueError(
                    f"gold relation {relation} violates domain constraint: "
                    f"{head.label}->{tail.label}"
                )
            candidates.append({
                "head": head_index,
                "tail": tail_index,
                "label": RELATION_TO_ID[relation],
                "allowed": [RELATION_TO_ID[x] for x in possible],
            })
    return candidates


class REHOCDataset(Dataset):
    def __init__(self, path, tokenizer, span_source="gold", max_length=256,
                 use_constraints=True, limit=None):
        self.path = str(path)
        self.documents = read_jsonl(path)
        if limit is not None:
            self.documents = self.documents[:limit]
        self.examples = []
        for document in self.documents:
            tokens = [token for sentence in document["sentences"] for token in sentence]
            encoded = tokenizer(
                tokens,
                is_split_into_words=True,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
            )
            word_ids = encoded.word_ids()
            word_to_subword = {}
            for subword_index, word_index in enumerate(word_ids):
                if word_index is not None:
                    word_to_subword.setdefault(word_index, []).append(subword_index)
            entities = flatten_spans(document, span_source)
            kept = []
            for entity in entities:
                if entity.start not in word_to_subword or entity.end not in word_to_subword:
                    raise ValueError(
                        f"{document['doc_key']}: entity {entity.key} was truncated; "
                        "raise --max-length or pre-segment the document"
                    )
                kept.append(entity)
            relations = gold_relations(document)
            candidates = generate_candidates(kept, relations, use_constraints)
            self.examples.append({
                "document": document,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "entities": kept,
                "subword_spans": [
                    (word_to_subword[e.start][0], word_to_subword[e.end][-1])
                    for e in kept
                ],
                "candidates": candidates,
                "gold_relations": relations,
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_documents(batch, pad_token_id=0):
    max_length = max(len(item["input_ids"]) for item in batch)
    input_ids, attention_mask = [], []
    for item in batch:
        size = len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * (max_length - size))
        attention_mask.append(item["attention_mask"] + [0] * (max_length - size))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "items": batch,
    }


def entity_type_ids(entities, device):
    return torch.tensor([ENTITY_TO_ID[e.label] for e in entities],
                        dtype=torch.long, device=device)
