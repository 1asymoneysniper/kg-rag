#!/usr/bin/env python3
import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from re_hoc.data import REHOCDataset, collate_documents
from re_hoc.model import REHOCModel
from train import evaluate, write_predictions


def main():
    parser = argparse.ArgumentParser(description="Run RE-HOC on SBCHA entity spans")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--span-source", choices=["gold", "predicted", "union"], default="predicted")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config_path = Path(args.checkpoint).with_name("resolved_config.json")
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    dataset = REHOCDataset(args.input_file, tokenizer, args.span_source, args.max_length)
    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=partial(collate_documents, pad_token_id=tokenizer.pad_token_id or 0),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = REHOCModel(
        args.encoder,
        pair_hidden_size=config["pair_hidden_size"],
        graph_layers=config["graph_layers"],
        graph_heads=config["graph_heads"],
        dropout=config["dropout"],
        freeze_encoder=config["freeze_encoder"],
        use_span_gate=config.get("use_span_gate", False),
        span_gate_lambda=config.get("span_gate_lambda", 0.2),
        ranking_loss_weight=config.get("ranking_loss_weight", 0.0),
        ranking_margin=config.get("ranking_margin", 0.5),
        context_pooling=config.get("context_pooling", "mean"),
        focal_gamma=config.get("focal_gamma", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics, predicted, scored = evaluate(model, data_loader, device)
    write_predictions(args.output_file, dataset, predicted, scored)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
