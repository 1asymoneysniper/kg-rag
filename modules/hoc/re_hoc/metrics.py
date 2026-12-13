from collections import Counter, defaultdict


def relation_set(document):
    return {
        (hs, he, ts, te, label)
        for sentence in document["relations"]
        for hs, he, ts, te, label in sentence
    }


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def evaluate_documents(gold_documents, predicted_by_doc):
    totals = Counter()
    per_type = defaultdict(Counter)
    overlap_totals = Counter()
    for document in gold_documents:
        gold = relation_set(document)
        pred = set(predicted_by_doc.get(document["doc_key"], []))
        gold_degree = Counter()
        for hs, he, ts, te, _ in gold:
            gold_degree[(hs, he)] += 1
            gold_degree[(ts, te)] += 1
        for key, bucket in ((gold & pred, "tp"), (pred - gold, "fp"), (gold - pred, "fn")):
            for relation in key:
                totals[bucket] += 1
                per_type[relation[-1]][bucket] += 1
                hs, he, ts, te, _ = relation
                if gold_degree[(hs, he)] > 1 or gold_degree[(ts, te)] > 1:
                    overlap_totals[bucket] += 1
    result = prf(totals["tp"], totals["fp"], totals["fn"])
    result["per_type"] = {
        label: prf(c["tp"], c["fp"], c["fn"])
        for label, c in sorted(per_type.items())
    }
    result["overlap"] = prf(overlap_totals["tp"], overlap_totals["fp"], overlap_totals["fn"])
    return result
