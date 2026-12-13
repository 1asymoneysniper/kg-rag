#!/usr/bin/env python3
"""Standalone SBCHA inference using the packaged seed-42 checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from houlsby_adapter.train_houlsby_span import (  # noqa: E402
    collate_span,
    predict_span_scores,
    read_pure_json,
    write_span_scores,
)
from scripts.decode_sbcha import decode_documents, load_jsonl, write_jsonl  # noqa: E402
from structure_aware_houlsby.train_sbcha import (  # noqa: E402
    StructureAwareHoulsbySpanForNer,
    make_dataset,
)


def resolve_path(value, config_path):
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def model_from_checkpoint(encoder, checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu")
    args = saved["args"]
    label2id = {str(label): int(index) for label, index in saved["label2id"].items()}
    model = StructureAwareHoulsbySpanForNer(
        bert_dir=str(encoder),
        num_labels=len(label2id),
        adapter_size=args.get("adapter_size", 128),
        span_adapter_size=args.get("span_adapter_size", 128),
        dropout=args.get("dropout", 0.1),
        use_mean_pool=args.get("use_mean_pool", True),
        loss_type=args.get("loss_type", "ce"),
        focal_gamma=args.get("focal_gamma", 2.0),
        ranking_lambda=args.get("ranking_lambda", 0.05),
        base_margin=args.get("base_margin", 0.4),
        minimum_margin=args.get("minimum_margin", 0.1),
        margin_regularization_lambda=args.get("margin_regularization_lambda", 0.0),
        gate_supervision_lambda=args.get("gate_supervision_lambda", 0.05),
        gate_sparsity_lambda=args.get("gate_sparsity_lambda", 1e-4),
        adapter_init_scale=args.get("adapter_init_scale", 1e-3),
        use_houlsby_adapters=not args.get("disable_houlsby_adapters", False),
        unfreeze_bert=args.get("unfreeze_bert", False),
        use_span_boundary_adapter=not args.get("disable_span_boundary_adapter", False),
        margin_mode=args.get("margin_mode", "fixed"),
    )
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device), label2id


def main():
    parser = argparse.ArgumentParser(description="Run standalone SBCHA nested NER")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--score-file")
    parser.add_argument("--config", default=str(MODULE_DIR / "module_config.json"))
    parser.add_argument("--encoder")
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    encoder = Path(args.encoder).resolve() if args.encoder else resolve_path(config["encoder"], config_path)
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else resolve_path(config["checkpoint"], config_path)
    input_path = Path(args.input_file).resolve()
    output_path = Path(args.output_file).resolve()
    score_path = Path(args.score_file).resolve() if args.score_file else output_path.with_suffix(".scores.jsonl")
    score_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, label2id = model_from_checkpoint(encoder, checkpoint, device)
    id2label = {index: label for label, index in label2id.items()}
    tokenizer = BertTokenizerFast.from_pretrained(encoder)
    examples = read_pure_json(input_path)

    class DatasetArgs:
        max_length = int(config.get("max_length", 256))
        max_span_width = int(config.get("max_span_width", 34))
        neg_ratio = -1
        hard_negative_target = 0.0
        hard_negative_warmup_ratio = 0.0
        hard_boundary_radius = 2
        hard_iou_threshold = 0.5
        ce_negative_sampling = "random"
        ranking_pair_target = 0.0
        num_epochs = 1

    dataset = make_dataset(examples, tokenizer, label2id, DatasetArgs(), False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(config.get("batch_size", 16)),
        shuffle=False,
        collate_fn=collate_span,
    )
    write_span_scores(input_path, str(score_path), predict_span_scores(model, loader, id2label, device))
    score_documents = load_jsonl(score_path)
    # Upstream scoring is sentence-local; the shared pipeline contract uses
    # document-level inclusive offsets. This is a no-op for the current
    # one-sentence HAZOP records and keeps multi-sentence input correct.
    for document in score_documents:
        cursor = 0
        for sentence, records in zip(document["sentences"], document["predicted_ner_scores"]):
            for record in records:
                record["start"] += cursor
                record["end"] += cursor
            cursor += len(sentence)
    write_jsonl(score_path, score_documents)
    decoded = decode_documents(
        score_documents,
        float(config.get("score_threshold", 2.65)),
        float(config.get("nms_threshold", 0.8)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, decoded)
    print(json.dumps({"documents": len(decoded), "output": str(output_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
