#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from re_hoc.data import REHOCDataset, collate_documents
from re_hoc.metrics import evaluate_documents
from re_hoc.model import REHOCModel
from re_hoc.schema import ID_TO_RELATION, RELATION_TYPES


def arguments():
    parser = argparse.ArgumentParser(description="Train the RE-HOC relation extractor")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--dev-file", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-span-source", choices=["gold", "predicted", "union"], default="gold")
    parser.add_argument("--dev-span-source", choices=["gold", "predicted", "union"], default="predicted")
    parser.add_argument("--test-span-source", choices=["gold", "predicted", "union"], default="predicted")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--task-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--negative-weight", type=float, default=0.25)
    parser.add_argument("--pair-hidden-size", type=int, default=256)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--graph-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--use-span-gate", action="store_true")
    parser.add_argument("--span-gate-lambda", type=float, default=0.2)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=0.5)
    parser.add_argument("--context-pooling", choices=["mean", "attentive"], default="mean")
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def loader(dataset, batch_size, shuffle, tokenizer, seed, workers):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        generator=generator,
        collate_fn=partial(collate_documents, pad_token_id=tokenizer.pad_token_id or 0),
    )


def move(batch, device):
    batch["input_ids"] = batch["input_ids"].to(device)
    batch["attention_mask"] = batch["attention_mask"].to(device)
    return batch


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    predicted = {}
    scored = {}
    for batch in data_loader:
        batch = move(batch, device)
        outputs = model(**batch)
        for item, logits in zip(batch["items"], outputs["logits"]):
            doc_key = item["document"]["doc_key"]
            predicted[doc_key] = []
            scored[doc_key] = []
            if not logits.numel():
                continue
            probabilities = logits.softmax(-1)
            scores, labels = probabilities.max(-1)
            for candidate, label_id, confidence in zip(
                    item["candidates"], labels.tolist(), scores.tolist()):
                if label_id == 0:
                    continue
                head = item["entities"][candidate["head"]]
                tail = item["entities"][candidate["tail"]]
                relation = (head.start, head.end, tail.start, tail.end,
                            ID_TO_RELATION[label_id])
                predicted[doc_key].append(relation)
                scored[doc_key].append((*relation, confidence, head.label, tail.label))
    metrics = evaluate_documents(data_loader.dataset.documents, predicted)
    return metrics, predicted, scored


def write_predictions(path, dataset, predicted, scored):
    with open(path, "w", encoding="utf-8") as stream:
        for document in dataset.documents:
            result = dict(document)
            count = len(document["sentences"])
            result["predicted_relations"] = [[] for _ in range(count)]
            result["predicted_relation_scores"] = [[] for _ in range(count)]
            offsets, cursor = [], 0
            for sentence in document["sentences"]:
                offsets.append((cursor, cursor + len(sentence) - 1))
                cursor += len(sentence)
            for relation in predicted.get(document["doc_key"], []):
                sentence_id = next(i for i, (a, b) in enumerate(offsets)
                                   if a <= relation[0] <= b)
                result["predicted_relations"][sentence_id].append(list(relation))
            for relation in scored.get(document["doc_key"], []):
                sentence_id = next(i for i, (a, b) in enumerate(offsets)
                                   if a <= relation[0] <= b)
                result["predicted_relation_scores"][sentence_id].append({
                    "head_start": relation[0], "head_end": relation[1],
                    "tail_start": relation[2], "tail_end": relation[3],
                    "label": relation[4], "score": relation[5],
                    "head_type": relation[6], "tail_type": relation[7],
                })
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")


def main():
    args = arguments()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "resolved_config.json", "w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    datasets = {
        "train": REHOCDataset(args.train_file, tokenizer, args.train_span_source,
                               args.max_length, limit=args.train_limit),
        "dev": REHOCDataset(args.dev_file, tokenizer, args.dev_span_source,
                             args.max_length, limit=args.eval_limit),
        "test": REHOCDataset(args.test_file, tokenizer, args.test_span_source,
                              args.max_length, limit=args.eval_limit),
    }
    loaders = {
        "train": loader(datasets["train"], args.batch_size, True, tokenizer,
                        args.seed, args.num_workers),
        "dev": loader(datasets["dev"], args.eval_batch_size, False, tokenizer,
                      args.seed, args.num_workers),
        "test": loader(datasets["test"], args.eval_batch_size, False, tokenizer,
                       args.seed, args.num_workers),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = REHOCModel(
        args.encoder, pair_hidden_size=args.pair_hidden_size,
        graph_layers=args.graph_layers, graph_heads=args.graph_heads,
        dropout=args.dropout, freeze_encoder=args.freeze_encoder,
        use_span_gate=args.use_span_gate, span_gate_lambda=args.span_gate_lambda,
        ranking_loss_weight=args.ranking_loss_weight,
        ranking_margin=args.ranking_margin,
        context_pooling=args.context_pooling,
        focal_gamma=args.focal_gamma,
    ).to(device)
    encoder_parameters, task_parameters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (encoder_parameters if name.startswith("encoder.") else task_parameters).append(parameter)
    optimizer = AdamW([
        {"params": encoder_parameters, "lr": args.encoder_lr},
        {"params": task_parameters, "lr": args.task_lr},
    ], weight_decay=args.weight_decay)
    updates_per_epoch = (len(loaders["train"]) + args.gradient_accumulation - 1) // args.gradient_accumulation
    total_updates = updates_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_updates * args.warmup_ratio), total_updates
    )
    class_weights = torch.ones(len(RELATION_TYPES), device=device)
    class_weights[0] = args.negative_weight
    best_f1, best_epoch = -1.0, None
    history_path = output_dir / "train_history.jsonl"
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, steps = 0.0, 0
        for batch_index, batch in enumerate(loaders["train"], 1):
            batch = move(batch, device)
            loss = model(**batch, class_weights=class_weights)["loss"]
            if loss is None:
                continue
            (loss / args.gradient_accumulation).backward()
            running_loss += loss.item()
            steps += 1
            if batch_index % args.gradient_accumulation == 0 or batch_index == len(loaders["train"]):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        dev_metrics, _, _ = evaluate(model, loaders["dev"], device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(steps, 1),
            "dev": dev_metrics,
            "elapsed_seconds": time.time() - started,
        }
        with open(history_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if dev_metrics["f1"] > best_f1:
            best_f1, best_epoch = dev_metrics["f1"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "dev_metrics": dev_metrics}, output_dir / "best_model.pt")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    dev_metrics, dev_pred, dev_scored = evaluate(model, loaders["dev"], device)
    test_metrics, test_pred, test_scored = evaluate(model, loaders["test"], device)
    dev_metrics["best_epoch"] = best_epoch
    test_metrics["best_epoch"] = best_epoch
    for name, value in (("dev_metrics.json", dev_metrics), ("test_metrics.json", test_metrics)):
        with open(output_dir / name, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    write_predictions(output_dir / "dev_predictions.jsonl", datasets["dev"], dev_pred, dev_scored)
    write_predictions(output_dir / "test_predictions.jsonl", datasets["test"], test_pred, test_scored)
    runtime = {
        "seconds": time.time() - started,
        "device": str(device),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    with open(output_dir / "runtime_stats.json", "w", encoding="utf-8") as stream:
        json.dump(runtime, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"best_epoch": best_epoch, "dev": dev_metrics,
                      "test": test_metrics, "runtime": runtime}, ensure_ascii=False))


if __name__ == "__main__":
    main()
