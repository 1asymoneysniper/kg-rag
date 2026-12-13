import re
import unicodedata
from collections import defaultdict, deque

from .io import document_from_dict, document_to_dict
from .schema import relation_is_allowed


# Operate on a validation copy. Compatibility forms such as ﹖, ． and ｡ fold
# to their ordinary punctuation without affecting model tokens or offsets.
_LIST_PREFIX = re.compile(r"^\d+\.[ \t]+")
_SENTENCE_END = re.compile(r"[。!?…‽\r\n\u2028\u2029.]+")
# Protect decimal and identifier dots before looking for terminators. Leading
# decimals require a numeric introducer (e.g. 为.5 or 升至.5). A completed
# predicate such as 上升 or 下降 may instead be followed by a new sentence.
_INTERNAL_DOT = re.compile(
    r"(?<=[0-9A-Za-z])\.(?=[0-9A-Za-z])"
    r"|(?:^|[=<>≤≥±+−(-]|为|约|至|达到|高于|低于|等于|大于|小于)[ \t]*\.(?=\d)"
    r"|(?<=[ \t])\.(?=\d+[ \t]+[A-Za-z%℃])"
)
_CLOSING = "’”」』）》】)]\"'"


def require_single_sentence(text):
    view = unicodedata.normalize("NFKC", text.strip())
    view = _LIST_PREFIX.sub("", view, count=1)
    view = _INTERNAL_DOT.sub(lambda match: match.group().replace(".", "_"), view)
    parts = _SENTENCE_END.split(view)
    if sum(bool(part.strip().lstrip(_CLOSING).strip()) for part in parts) > 1:
        raise ValueError("仅支持单句输入，请按句拆分后分别提交")


def text_to_record(text, doc_key="input-0"):
    require_single_sentence(text)
    tokens = [character for character in text.strip() if not character.isspace()]
    return {
        "doc_key": doc_key,
        "sentences": [tokens],
        "ner": [[]],
        "relations": [[]],
    }


def sbcha_output_to_hoc_input(record):
    result = dict(record)
    sentence_count = len(result["sentences"])
    result.setdefault("ner", [[] for _ in range(sentence_count)])
    result.setdefault("relations", [[] for _ in range(sentence_count)])
    result.setdefault("predicted_ner", [[] for _ in range(sentence_count)])
    result["predicted_relations"] = [[] for _ in range(sentence_count)]
    return result


def resolved_relations(record, entity_field="predicted_ner", relation_field="predicted_relations",
                       *, score_predictions=False):
    """Yield typed relation endpoints with compatible support for archived predictions."""
    fields = ("head_start", "head_end", "tail_start", "tail_end", "label")
    scores = defaultdict(deque)
    score_rows = record.get("predicted_relation_scores", []) if relation_field == "predicted_relations" else []
    for sid, sentence in enumerate(score_rows):
        for item in sentence:
            key = tuple(item[field] for field in fields)
            scores[sid, key].append(item)

    types = defaultdict(set)
    for sid, entities in enumerate(record[entity_field]):
        for start, end, label, *_ in entities:
            types[sid, start, end].add(label)

    for sid, sentence in enumerate(record.get(relation_field, [])):
        for hs, he, ts, te, label in sentence:
            key = (hs, he, ts, te, label)
            items = scores[sid, key]
            item = items.popleft() if items else {}
            heads = types[sid, hs, he]
            tails = types[sid, ts, te]
            if "head_type" in item:
                heads = heads.intersection([item["head_type"]])
            if "tail_type" in item:
                tails = tails.intersection([item["tail_type"]])
            pairs = [(h, t) for h in heads for t in tails]
            legal = [(h, t) for h, t in pairs if relation_is_allowed(label, h, t)]
            if len(legal) == 1:
                head_type, tail_type = legal[0]
            elif score_predictions and not legal:
                # Keep illegal predictions in the metric. None identifies an
                # unresolved endpoint and cannot match a validated gold type.
                head_type = next(iter(heads)) if len(heads) == 1 else None
                tail_type = next(iter(tails)) if len(tails) == 1 else None
            else:
                raise ValueError(f"{record['doc_key']} 句 {sid} 关系 {key} 无法确定唯一端点类型，"
                                 f"合法候选为 {sorted(legal)}")
            yield sid, {**dict(zip(fields, key)), "head_type": head_type,
                        "tail_type": tail_type, "confidence": item.get("score")}


def hoc_output_to_graph_records(record):
    nodes = []
    node_ids = {}
    tokens = [token for part in record["sentences"] for token in part]
    for sentence_id, sentence in enumerate(record.get("predicted_ner", [])):
        for start, end, label, *rest in sentence:
            node_id = f"{record['doc_key']}::{sentence_id}::{start}::{end}::{label}"
            node_ids[(sentence_id, start, end, label)] = node_id
            nodes.append({
                "id": node_id,
                "name": "".join(tokens[int(start):int(end) + 1]),
                "entity_type": str(label),
                "doc_key": record["doc_key"],
                "sentence_id": sentence_id,
                "start": int(start),
                "end": int(end),
            })
    edges = []
    for sid, rel in resolved_relations(record):
        hs, he = rel["head_start"], rel["head_end"]
        ts, te = rel["tail_start"], rel["tail_end"]
        edges.append({
            "start_id": node_ids[sid, hs, he, rel["head_type"]],
            "end_id": node_ids[sid, ts, te, rel["tail_type"]],
            "relation_type": rel["label"], "doc_key": record["doc_key"], "sentence_id": sid,
            "head_start": hs, "head_end": he, "tail_start": ts, "tail_end": te,
            "confidence": rel["confidence"],
        })
    return nodes, edges


def normalize_equipment_tag(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper())


__all__ = [
    "document_from_dict",
    "document_to_dict",
    "text_to_record",
    "sbcha_output_to_hoc_input",
    "hoc_output_to_graph_records",
    "normalize_equipment_tag",
]
