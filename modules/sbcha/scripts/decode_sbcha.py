#!/usr/bin/env python3
"""Select the SBCHA global threshold on dev, then evaluate test once."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def overlap_ratio(a: tuple[int, int], b: tuple[int, int]) -> float:
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    if not intersection:
        return 0.0
    return intersection / min(a[1] - a[0] + 1, b[1] - b[0] + 1)


def decode_records(records: list[dict], threshold: float, nms_threshold: float) -> list[list]:
    candidates = [dict(item) for item in records if float(item["score"]) >= threshold]
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    selected = []
    for item in candidates:
        conflict = any(
            item["label"] == chosen["label"]
            and overlap_ratio((int(item["start"]), int(item["end"])),
                              (int(chosen["start"]), int(chosen["end"]))) >= nms_threshold
            for chosen in selected
        )
        if not conflict:
            selected.append(item)
    selected.sort(key=lambda item: (int(item["start"]), int(item["end"]), str(item["label"])))
    return [[int(item["start"]), int(item["end"]), str(item["label"])] for item in selected]


def decode_documents(score_documents: list[dict], threshold: float, nms_threshold: float) -> list[dict]:
    output = []
    for document in score_documents:
        decoded = {key: value for key, value in document.items() if key != "predicted_ner_scores"}
        decoded["predicted_ner"] = [
            decode_records(records, threshold, nms_threshold)
            for records in document.get("predicted_ner_scores", [])
        ]
        decoded["predicted_relations"] = [[] for _ in decoded["predicted_ner"]]
        output.append(decoded)
    return output


def metrics(documents: list[dict]) -> dict:
    gold_total = pred_total = true_positive = 0
    for document in documents:
        for gold, predicted in zip(document.get("ner", []), document.get("predicted_ner", [])):
            gold_set = {tuple(item) for item in gold}
            predicted_set = {tuple(item) for item in predicted}
            gold_total += len(gold_set)
            pred_total += len(predicted_set)
            true_positive += len(gold_set & predicted_set)
    precision = true_positive / pred_total if pred_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "gold": gold_total, "pred": pred_total, "tp": true_positive}


def write_jsonl(path: Path, documents: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--test-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nms-threshold", type=float, default=0.8)
    args = parser.parse_args()

    dev_scores = load_jsonl(args.dev_scores)
    best = None
    best_documents = None
    for index in range(101):
        threshold = index / 20.0
        documents = decode_documents(dev_scores, threshold, args.nms_threshold)
        result = metrics(documents)
        key = (result["f1"], result["precision"], result["recall"], threshold)
        if best is None or key > best[0]:
            best = (key, threshold, result)
            best_documents = documents

    assert best is not None and best_documents is not None
    _, threshold, dev_metrics = best
    test_documents = decode_documents(load_jsonl(args.test_scores), threshold, args.nms_threshold)
    test_metrics = metrics(test_documents)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "ent_pred_dev_final.json", best_documents)
    write_jsonl(output_dir / "ent_pred_test_final.json", test_documents)
    summary = {
        "model": "SBCHA",
        "selection": "global score threshold selected by dev exact-match micro-F1",
        "decoder": "same-type NMS",
        "nms_threshold": args.nms_threshold,
        "score_threshold": threshold,
        "dev": dev_metrics,
        "test": test_metrics,
    }
    (output_dir / "decode_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
