#!/usr/bin/env python3
"""Structure-aware Boundary-Calibrated Houlsby Adapter for nested span NER."""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from houlsby_adapter.train_houlsby_span import (  # noqa: E402
    HoulsbyBertOutput,
    SpanDataset,
    build_label_maps,
    collate_span,
    evaluate,
    predict_span_map,
    predict_span_scores,
    pure_evaluate_file,
    read_pure_json,
    set_seed,
    write_pure_predictions,
    write_span_scores,
)


class StructuredHardNegativeSpanDataset(SpanDataset):
    """Mix random negatives with boundary/overlap/containment hard negatives."""

    def __init__(
        self,
        *args,
        hard_negative_target=0.5,
        hard_negative_warmup_ratio=0.2,
        hard_boundary_radius=2,
        hard_iou_threshold=0.5,
        ce_negative_sampling="structured_mix",
        ranking_pair_target=-1.0,
        num_epochs=150,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.hard_negative_target = hard_negative_target
        self.hard_negative_warmup_ratio = hard_negative_warmup_ratio
        self.hard_boundary_radius = hard_boundary_radius
        self.hard_iou_threshold = hard_iou_threshold
        if ce_negative_sampling not in {"structured_mix", "random"}:
            raise ValueError(f"Unsupported CE negative sampling: {ce_negative_sampling}")
        self.ce_negative_sampling = ce_negative_sampling
        self.ranking_pair_target = ranking_pair_target
        self.num_epochs = max(1, num_epochs)
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    @property
    def current_hard_fraction(self):
        if (
            not self.train
            or self.ce_negative_sampling != "structured_mix"
            or self.hard_negative_target <= 0
        ):
            return 0.0
        ramp_epochs = max(1, round(self.num_epochs * self.hard_negative_warmup_ratio))
        return self.hard_negative_target * min(1.0, self.epoch / ramp_epochs)

    @property
    def current_ranking_pair_fraction(self):
        if not self.train:
            return 0.0
        target = (
            self.hard_negative_target
            if self.ranking_pair_target < 0
            else self.ranking_pair_target
        )
        if target <= 0:
            return 0.0
        ramp_epochs = max(1, round(self.num_epochs * self.hard_negative_warmup_ratio))
        return target * min(1.0, self.epoch / ramp_epochs)

    @staticmethod
    def _overlap_iou(span, gold):
        start, end = span
        gold_start, gold_end = gold
        intersection = max(0, min(end, gold_end) - max(start, gold_start) + 1)
        if intersection == 0:
            return 0.0
        union = max(end, gold_end) - min(start, gold_start) + 1
        return intersection / union

    def _hard_match(self, start, end, positives):
        best = None
        for gold_start, gold_end, _, _, label_id in positives:
            iou = self._overlap_iou((start, end), (gold_start, gold_end))
            distance = abs(start - gold_start) + abs(end - gold_end)
            boundary_neighbor = (
                iou > 0
                and abs(start - gold_start) <= self.hard_boundary_radius
                and abs(end - gold_end) <= self.hard_boundary_radius
            )
            contains = (
                (start <= gold_start and end >= gold_end)
                or (gold_start <= start and gold_end >= end)
            ) and iou > 0
            if not (boundary_neighbor or contains or iou >= self.hard_iou_threshold):
                continue
            score = (int(boundary_neighbor), int(contains), iou, -distance)
            if best is None or score > best[0]:
                best = (score, (gold_start, gold_end, label_id))
        return None if best is None else best[1]

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex.tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=False,
        )
        word_ids = enc.word_ids()
        first_tok, last_tok = {}, {}
        for tok_idx, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            first_tok.setdefault(word_id, tok_idx)
            last_tok[word_id] = tok_idx

        positive_map = {(s, e): self.label2id[label] for s, e, label in ex.spans}
        valid_words = sorted(first_tok)
        valid_word_set = set(valid_words)
        candidates = []
        for start in valid_words:
            max_end = min(start + self.max_span_width - 1, len(ex.tokens) - 1)
            for end in range(start, max_end + 1):
                if end not in valid_word_set:
                    continue
                candidates.append(
                    (start, end, first_tok[start], last_tok[end], positive_map.get((start, end), 0))
                )

        positives = [candidate for candidate in candidates if candidate[4] != 0]
        negatives = [candidate for candidate in candidates if candidate[4] == 0]
        selected_hard = []
        selected_easy = []
        ranking_hard = []
        hard_matches = {}
        if self.train and self.neg_ratio >= 0:
            target_count = min(len(negatives), max(len(positives) * self.neg_ratio, 20))
            hard_pool, easy_pool = [], []
            for candidate in negatives:
                match = self._hard_match(candidate[0], candidate[1], positives)
                if match is None:
                    easy_pool.append(candidate)
                else:
                    hard_pool.append(candidate)
                    hard_matches[(candidate[0], candidate[1])] = match

            ranking_count = min(
                len(hard_pool), round(target_count * self.current_ranking_pair_fraction)
            )
            ranking_hard = random.sample(hard_pool, ranking_count) if ranking_count else []

            if self.ce_negative_sampling == "random":
                ce_negatives = random.sample(negatives, target_count) if target_count else []
                selected_hard = [
                    candidate
                    for candidate in ce_negatives
                    if (candidate[0], candidate[1]) in hard_matches
                ]
                selected_easy = [
                    candidate
                    for candidate in ce_negatives
                    if (candidate[0], candidate[1]) not in hard_matches
                ]
            else:
                hard_count = min(
                    len(hard_pool), round(target_count * self.current_hard_fraction)
                )
                if hard_count == ranking_count:
                    selected_hard = list(ranking_hard)
                else:
                    selected_hard = random.sample(hard_pool, hard_count) if hard_count else []
                easy_count = target_count - len(selected_hard)
                if easy_count <= len(easy_pool):
                    selected_easy = random.sample(easy_pool, easy_count)
                else:
                    selected_easy = list(easy_pool)
                    used = {(x[0], x[1]) for x in selected_hard}
                    remainder = [x for x in hard_pool if (x[0], x[1]) not in used]
                    fill = min(len(remainder), easy_count - len(selected_easy))
                    added_hard = random.sample(remainder, fill) if fill else []
                    selected_hard.extend(added_hard)
                ce_negatives = selected_hard + selected_easy
        else:
            selected_easy = negatives
            ce_negatives = negatives

        selected = positives + ce_negatives
        selected_keys = {(x[0], x[1]) for x in selected}
        for candidate in ranking_hard:
            if (candidate[0], candidate[1]) not in selected_keys:
                selected.append(candidate)
                selected_keys.add((candidate[0], candidate[1]))
        random.shuffle(selected)
        if not selected:
            selected = [(0, 0, 0, 0, 0)]
        index_by_span = {(x[0], x[1]): i for i, x in enumerate(selected)}
        ce_keys = {(x[0], x[1]) for x in positives + ce_negatives}
        entity_loss_mask = [
            1.0 if (candidate[0], candidate[1]) in ce_keys else 0.0
            for candidate in selected
        ]

        ranking_pos_indices, ranking_neg_indices, ranking_type_ids = [], [], []
        structured_targets = [0.0] * len(selected)
        structured_masks = [0.0] * len(selected)
        for negative in ce_negatives:
            neg_key = (negative[0], negative[1])
            neg_idx = index_by_span[neg_key]
            structured_masks[neg_idx] = 1.0
            if neg_key in hard_matches:
                structured_targets[neg_idx] = 1.0
        for negative in ranking_hard:
            neg_key = (negative[0], negative[1])
            match = hard_matches.get(neg_key)
            if match is None:
                continue
            gold_start, gold_end, label_id = match
            pos_idx = index_by_span[(gold_start, gold_end)]
            neg_idx = index_by_span[neg_key]
            ranking_pos_indices.append(pos_idx)
            ranking_neg_indices.append(neg_idx)
            ranking_type_ids.append(label_id)
            structured_targets[pos_idx] = 1.0
            structured_targets[neg_idx] = 1.0
            structured_masks[pos_idx] = 1.0
            structured_masks[neg_idx] = 1.0

        start_labels = [0] * len(enc["input_ids"])
        end_labels = [0] * len(enc["input_ids"])
        for start, end, _ in ex.spans:
            if start in first_tok and end in last_tok:
                start_labels[first_tok[start]] = 1
                end_labels[last_tok[end]] = 1

        return {
            "guid": ex.guid,
            "tokens": ex.tokens,
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "token_type_ids": enc.get("token_type_ids", [0] * len(enc["input_ids"])),
            "span_word_starts": [x[0] for x in selected],
            "span_word_ends": [x[1] for x in selected],
            "span_starts": [x[2] for x in selected],
            "span_ends": [x[3] for x in selected],
            "span_labels": [x[4] for x in selected],
            "entity_loss_mask": entity_loss_mask,
            "start_labels": start_labels,
            "end_labels": end_labels,
            "gold_spans": ex.spans,
            "ranking_pos_indices": ranking_pos_indices,
            "ranking_neg_indices": ranking_neg_indices,
            "ranking_type_ids": ranking_type_ids,
            "structured_targets": structured_targets,
            "structured_masks": structured_masks,
        }


def collate_structured_span(batch):
    output = collate_span(batch)
    max_spans = output["span_labels"].size(1)
    max_pairs = max(1, max(len(item["ranking_type_ids"]) for item in batch))
    for key in ["entity_loss_mask", "structured_targets", "structured_masks"]:
        rows = [item[key] + [0.0] * (max_spans - len(item[key])) for item in batch]
        output[key] = torch.tensor(rows, dtype=torch.float)
    for key in ["ranking_pos_indices", "ranking_neg_indices", "ranking_type_ids"]:
        rows = [item[key] + [0] * (max_pairs - len(item[key])) for item in batch]
        output[key] = torch.tensor(rows, dtype=torch.long)
    output["ranking_mask"] = torch.tensor(
        [[1] * len(item["ranking_type_ids"]) + [0] * (max_pairs - len(item["ranking_type_ids"])) for item in batch],
        dtype=torch.bool,
    )
    return output


class GatedSpanBoundaryAdapter(nn.Module):
    def __init__(self, span_dim, bottleneck_size=128, init_scale=1e-3):
        super().__init__()
        self.down = nn.Linear(span_dim, bottleneck_size)
        self.activation = nn.GELU(approximate="tanh")
        self.up = nn.Linear(bottleneck_size, span_dim)
        self.gate_norm = nn.LayerNorm(span_dim)
        self.gate = nn.Sequential(
            nn.Linear(span_dim, bottleneck_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(bottleneck_size, 1),
        )
        for layer in [self.down, self.up, self.gate[0]]:
            nn.init.trunc_normal_(layer.weight, std=init_scale, a=-2 * init_scale, b=2 * init_scale)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate[2].weight)
        nn.init.constant_(self.gate[2].bias, -2.0)

    def forward(self, span_repr):
        delta = self.up(self.activation(self.down(span_repr)))
        gate_logit = self.gate(self.gate_norm(span_repr)).squeeze(-1)
        gate = torch.sigmoid(gate_logit)
        return span_repr + gate.unsqueeze(-1) * delta, gate, gate_logit


class StructureAwareHoulsbySpanForNer(nn.Module):
    def __init__(
        self,
        bert_dir,
        num_labels,
        adapter_size=128,
        span_adapter_size=128,
        dropout=0.1,
        use_mean_pool=True,
        loss_type="ce",
        focal_gamma=2.0,
        ranking_lambda=0.05,
        base_margin=0.4,
        minimum_margin=0.1,
        margin_regularization_lambda=1e-3,
        gate_supervision_lambda=0.05,
        gate_sparsity_lambda=1e-4,
        adapter_init_scale=1e-3,
        use_houlsby_adapters=True,
        unfreeze_bert=False,
        use_span_boundary_adapter=True,
        margin_mode="learned",
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_dir)
        hidden = self.bert.config.hidden_size
        self.use_houlsby_adapters = use_houlsby_adapters
        self.unfreeze_bert = unfreeze_bert
        if use_houlsby_adapters:
            for layer in self.bert.encoder.layer:
                layer.attention.output = HoulsbyBertOutput(
                    layer.attention.output, hidden, adapter_size, adapter_init_scale
                )
                layer.output = HoulsbyBertOutput(
                    layer.output, hidden, adapter_size, adapter_init_scale
                )
        if unfreeze_bert:
            for parameter in self.bert.parameters():
                parameter.requires_grad = True
        else:
            self.freeze_pretrained_bert()
        self.use_mean_pool = use_mean_pool
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.ranking_lambda = ranking_lambda
        self.base_margin = base_margin
        self.minimum_margin = minimum_margin
        self.margin_regularization_lambda = margin_regularization_lambda
        self.gate_supervision_lambda = gate_supervision_lambda
        self.gate_sparsity_lambda = gate_sparsity_lambda
        self.use_span_boundary_adapter = use_span_boundary_adapter
        self.margin_mode = margin_mode
        self.width_embedding = nn.Embedding(64, 64)
        span_dim = hidden * 3 + 64 if use_mean_pool else hidden * 2 + 64
        self.dropout = nn.Dropout(dropout)
        self.span_boundary_adapter = (
            GatedSpanBoundaryAdapter(span_dim, span_adapter_size, adapter_init_scale)
            if use_span_boundary_adapter else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(span_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )
        if margin_mode == "learned":
            initial_softplus = max(base_margin - minimum_margin, 1e-4)
            raw_initial = math.log(math.expm1(initial_softplus))
            self.type_margin_raw = nn.Parameter(torch.full((num_labels,), raw_initial))
        elif margin_mode == "fixed":
            self.register_buffer("fixed_type_margins", torch.full((num_labels,), base_margin))
        else:
            raise ValueError(f"Unsupported margin_mode: {margin_mode}")

    def freeze_pretrained_bert(self):
        for parameter in self.bert.parameters():
            parameter.requires_grad = False
        if self.use_houlsby_adapters:
            for name, parameter in self.bert.named_parameters():
                if ".adapter." in name or ".LayerNorm." in name:
                    parameter.requires_grad = True

    def type_margins(self):
        if self.margin_mode == "learned":
            return self.minimum_margin + nn.functional.softplus(self.type_margin_raw)
        return self.fixed_type_margins

    def _span_representations(self, sequence, span_starts, span_ends):
        batch_index = torch.arange(sequence.size(0), device=sequence.device).unsqueeze(1)
        pieces = [sequence[batch_index, span_starts], sequence[batch_index, span_ends]]
        if self.use_mean_pool:
            widths = (span_ends - span_starts + 1).clamp(min=1).unsqueeze(-1).to(sequence.dtype)
            zeros = torch.zeros(
                sequence.size(0), 1, sequence.size(-1), device=sequence.device, dtype=sequence.dtype
            )
            cumulative = torch.cat([zeros, sequence.cumsum(dim=1)], dim=1)
            pieces.append(
                (cumulative[batch_index, span_ends + 1] - cumulative[batch_index, span_starts]) / widths
            )
        width_ids = (span_ends - span_starts).clamp(min=0, max=63)
        pieces.append(self.width_embedding(width_ids))
        return torch.cat(pieces, dim=-1)

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        span_starts,
        span_ends,
        span_labels=None,
        span_mask=None,
        entity_loss_mask=None,
        ranking_pos_indices=None,
        ranking_neg_indices=None,
        ranking_type_ids=None,
        ranking_mask=None,
        structured_targets=None,
        structured_masks=None,
        start_labels=None,
        end_labels=None,
    ):
        sequence = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state
        raw_span_repr = self._span_representations(sequence, span_starts, span_ends)
        if self.span_boundary_adapter is not None:
            span_repr, gates, gate_logits = self.span_boundary_adapter(raw_span_repr)
        else:
            span_repr = raw_span_repr
            gates = raw_span_repr.new_zeros(raw_span_repr.shape[:2])
            gate_logits = raw_span_repr.new_zeros(raw_span_repr.shape[:2])
        logits = self.classifier(self.dropout(span_repr))
        output = {"logits": logits, "gates": gates, "type_margins": self.type_margins()}
        if span_labels is None:
            return output

        active = span_mask.bool()
        entity_active = active
        if entity_loss_mask is not None:
            entity_active = entity_active & entity_loss_mask.bool()
        if not entity_active.any():
            raise RuntimeError("No spans selected for the entity classification loss")
        flat_logits = logits[entity_active]
        flat_labels = span_labels[entity_active]
        ce = nn.functional.cross_entropy(flat_logits, flat_labels, reduction="none")
        if self.loss_type == "focal":
            entity_loss = (((1.0 - torch.exp(-ce)) ** self.focal_gamma) * ce).mean()
        else:
            entity_loss = ce.mean()
        loss = entity_loss
        output["entity_loss"] = entity_loss

        if ranking_mask is not None and ranking_mask.any():
            batch_index = torch.arange(logits.size(0), device=logits.device).unsqueeze(1)
            pos_logits = logits[batch_index, ranking_pos_indices]
            neg_logits = logits[batch_index, ranking_neg_indices]
            type_ids = ranking_type_ids.unsqueeze(-1)
            pos_scores = pos_logits.gather(-1, type_ids).squeeze(-1)
            neg_scores = neg_logits.gather(-1, type_ids).squeeze(-1)
            margins = self.type_margins()[ranking_type_ids]
            ranking_loss = nn.functional.relu(margins + neg_scores - pos_scores)[ranking_mask].mean()
        else:
            ranking_loss = logits.sum() * 0.0
        if self.margin_mode == "learned":
            margin_reg = ((self.type_margins()[1:] - self.base_margin) ** 2).mean()
        else:
            margin_reg = logits.sum() * 0.0
        loss = loss + self.ranking_lambda * ranking_loss
        loss = loss + self.margin_regularization_lambda * margin_reg
        output["ranking_loss"] = ranking_loss
        output["margin_regularization"] = margin_reg

        if (
            self.span_boundary_adapter is not None
            and structured_masks is not None
            and structured_masks.bool().any()
        ):
            supervised = structured_masks.bool()
            gate_loss = nn.functional.binary_cross_entropy_with_logits(
                gate_logits[supervised], structured_targets[supervised]
            )
            loss = loss + self.gate_supervision_lambda * gate_loss
        else:
            gate_loss = logits.sum() * 0.0
        if self.span_boundary_adapter is not None:
            gate_sparsity = gates[active].mean()
            loss = loss + self.gate_sparsity_lambda * gate_sparsity
        else:
            gate_sparsity = logits.sum() * 0.0
        output["gate_loss"] = gate_loss
        output["gate_sparsity"] = gate_sparsity
        output["loss"] = loss
        return output

    def count_trainable_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def trainable_parameter_breakdown(self):
        groups = {
            "bert_encoder": 0,
            "token_adapters": 0,
            "layer_norms": 0,
            "span_boundary_adapter": 0,
            "span_gate": 0,
            "type_margins": 0,
            "span_head": 0,
            "unexpected_bert": 0,
        }
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("bert.") and self.unfreeze_bert:
                groups["bert_encoder"] += parameter.numel()
            elif name.startswith("bert.") and ".adapter." in name:
                groups["token_adapters"] += parameter.numel()
            elif name.startswith("bert.") and ".LayerNorm." in name:
                groups["layer_norms"] += parameter.numel()
            elif name.startswith("bert."):
                groups["unexpected_bert"] += parameter.numel()
            elif name.startswith("span_boundary_adapter.gate"):
                groups["span_gate"] += parameter.numel()
            elif name.startswith("span_boundary_adapter"):
                groups["span_boundary_adapter"] += parameter.numel()
            elif name == "type_margin_raw":
                groups["type_margins"] += parameter.numel()
            else:
                groups["span_head"] += parameter.numel()
        return groups


def parse_args():
    parser = argparse.ArgumentParser(description="Train SBCHA for nested Span NER")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--bert_dir", default="/root/autodl-tmp/models/bert-base-chinese")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_span_width", type=int, default=34)
    parser.add_argument("--neg_ratio", type=int, default=10)
    parser.add_argument("--hard_negative_target", type=float, default=0.5)
    parser.add_argument("--hard_negative_warmup_ratio", type=float, default=0.2)
    parser.add_argument("--hard_boundary_radius", type=int, default=2)
    parser.add_argument("--hard_iou_threshold", type=float, default=0.5)
    parser.add_argument(
        "--ce_negative_sampling",
        choices=["structured_mix", "random"],
        default="structured_mix",
        help="Negative sampling used only by the entity classification loss.",
    )
    parser.add_argument(
        "--ranking_pair_target",
        type=float,
        default=-1.0,
        help=(
            "Target fraction of independently mined structured pairs for ranking; "
            "negative values preserve the legacy coupling to hard_negative_target."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=150)
    parser.add_argument("--task_learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument(
        "--lr_scheduler",
        choices=["linear", "dev_plateau"],
        default="linear",
        help="Linear step scheduler or Dev-F1-driven piecewise learning-rate reduction.",
    )
    parser.add_argument(
        "--scheduler_total_steps",
        type=int,
        default=0,
        help="Override the linear scheduler horizon; 0 uses actual optimizer steps.",
    )
    parser.add_argument("--plateau_patience", type=int, default=10)
    parser.add_argument(
        "--plateau_lr_values",
        default="1e-4,3e-5,1e-5",
        help="Comma-separated learning rates after the initial task learning rate.",
    )
    parser.add_argument(
        "--epoch_sampling_multiplier",
        type=float,
        default=1.0,
        help="Number of shuffled training-loader passes consumed per reported epoch.",
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.0,
        help="EMA decay for trainable parameters; 0 disables EMA.",
    )
    parser.add_argument(
        "--topk_average",
        type=int,
        default=0,
        help="Keep this many Dev-best trainable checkpoints and select top-3/top-5 averaging on Dev.",
    )
    parser.add_argument("--adapter_size", type=int, default=128)
    parser.add_argument("--span_adapter_size", type=int, default=128)
    parser.add_argument("--adapter_init_scale", type=float, default=1e-3)
    parser.add_argument("--disable_houlsby_adapters", action="store_true")
    parser.add_argument("--unfreeze_bert", action="store_true")
    parser.add_argument("--bert_learning_rate", type=float, default=2e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_mean_pool", action="store_true")
    parser.add_argument("--loss_type", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--ranking_lambda", type=float, default=0.05)
    parser.add_argument(
        "--ranking_lambda_warmup_ratio",
        type=float,
        default=0.0,
        help="Ramp ranking lambda from zero over this fraction of training epochs; 0 keeps it fixed.",
    )
    parser.add_argument("--base_margin", type=float, default=0.4)
    parser.add_argument("--minimum_margin", type=float, default=0.1)
    parser.add_argument("--margin_regularization_lambda", type=float, default=1e-3)
    parser.add_argument("--gate_supervision_lambda", type=float, default=0.05)
    parser.add_argument("--gate_sparsity_lambda", type=float, default=1e-4)
    parser.add_argument("--disable_span_boundary_adapter", action="store_true")
    parser.add_argument("--margin_mode", choices=["fixed", "learned"], default="learned")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_dataset(examples, tokenizer, label2id, args, train):
    return StructuredHardNegativeSpanDataset(
        examples,
        tokenizer,
        label2id,
        args.max_length,
        args.max_span_width,
        args.neg_ratio if train else -1,
        train,
        hard_negative_target=args.hard_negative_target if train else 0.0,
        hard_negative_warmup_ratio=args.hard_negative_warmup_ratio,
        hard_boundary_radius=args.hard_boundary_radius,
        hard_iou_threshold=args.hard_iou_threshold,
        ce_negative_sampling=args.ce_negative_sampling,
        ranking_pair_target=args.ranking_pair_target if train else 0.0,
        num_epochs=args.num_epochs,
    )


def main():
    args = parse_args()
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")
    if args.epoch_sampling_multiplier < 1.0:
        raise ValueError("epoch_sampling_multiplier must be >= 1.0")
    if args.ranking_lambda_warmup_ratio < 0.0:
        raise ValueError("ranking_lambda_warmup_ratio must be >= 0")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1)")
    if args.ema_decay > 0.0 and args.topk_average > 0:
        raise ValueError("EMA and top-k averaging are separate controlled experiments")
    if args.topk_average not in {0, 3, 5}:
        raise ValueError("topk_average must be 0, 3, or 5")
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    train_examples = read_pure_json(data_dir / "train.json")
    dev_examples = read_pure_json(data_dir / "dev.json")
    test_examples = read_pure_json(data_dir / "test.json")
    label2id, id2label = build_label_maps(train_examples + dev_examples + test_examples)
    tokenizer = BertTokenizerFast.from_pretrained(args.bert_dir)
    train_dataset = make_dataset(train_examples, tokenizer, label2id, args, True)
    dev_dataset = make_dataset(dev_examples, tokenizer, label2id, args, False)
    test_dataset = make_dataset(test_examples, tokenizer, label2id, args, False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_structured_span)
    dev_loader = DataLoader(dev_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_structured_span)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_structured_span)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructureAwareHoulsbySpanForNer(
        bert_dir=args.bert_dir,
        num_labels=len(label2id),
        adapter_size=args.adapter_size,
        span_adapter_size=args.span_adapter_size,
        dropout=args.dropout,
        use_mean_pool=args.use_mean_pool,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        ranking_lambda=args.ranking_lambda,
        base_margin=args.base_margin,
        minimum_margin=args.minimum_margin,
        margin_regularization_lambda=args.margin_regularization_lambda,
        gate_supervision_lambda=args.gate_supervision_lambda,
        gate_sparsity_lambda=args.gate_sparsity_lambda,
        adapter_init_scale=args.adapter_init_scale,
        use_houlsby_adapters=not args.disable_houlsby_adapters,
        unfreeze_bert=args.unfreeze_bert,
        use_span_boundary_adapter=not args.disable_span_boundary_adapter,
        margin_mode=args.margin_mode,
    ).to(device)
    breakdown = model.trainable_parameter_breakdown()
    if breakdown["unexpected_bert"]:
        raise RuntimeError(f"Unexpected trainable BERT parameters: {breakdown}")
    micro_batches_schedule = [
        round(len(train_loader) * args.epoch_sampling_multiplier * epoch)
        - round(len(train_loader) * args.epoch_sampling_multiplier * (epoch - 1))
        for epoch in range(1, args.num_epochs + 1)
    ]
    optimizer_updates_schedule = [
        math.ceil(micro_batches / args.gradient_accumulation_steps)
        for micro_batches in micro_batches_schedule
    ]
    total_steps = max(1, sum(optimizer_updates_schedule))
    updates_per_epoch = total_steps / args.num_epochs
    scheduler_total_steps = (
        args.scheduler_total_steps if args.scheduler_total_steps > 0 else total_steps
    )
    config = vars(args).copy()
    config.update({
        "model": "PureBERT" if args.unfreeze_bert and args.disable_houlsby_adapters else "SBCHA",
        "full_name": "Trainable BERT with original span classifier" if args.unfreeze_bert and args.disable_houlsby_adapters else "Structure-aware Boundary-Calibrated Houlsby Adapter",
        "architecture": (
            "trainable BERT + original span classifier; no Houlsby or span boundary adapter"
            if args.unfreeze_bert and args.disable_houlsby_adapters and args.disable_span_boundary_adapter
            else (
                "frozen BERT + two Houlsby token adapters per layer + gated span boundary adapter"
                if not args.disable_span_boundary_adapter
                else "frozen BERT + two Houlsby token adapters per layer; no span boundary adapter"
            )
        ),
        "hard_negative_policy": (
            "curriculum mixture of random and boundary/overlap/containment CE negatives"
            if args.ce_negative_sampling == "structured_mix"
            else "random CE negatives; structured pairs are mined independently for ranking"
        ),
        "ranking_pair_policy": (
            "legacy coupling to CE hard-negative target"
            if args.ranking_pair_target < 0
            else f"independent structured-pair curriculum to {args.ranking_pair_target:.3f}"
        ),
        "decoder": "independent span argmax; no threshold; no NMS",
        "checkpoint_selection": (
            "top-3 versus top-5 averaging of Dev-best trainable checkpoints; select only by Dev exact-match micro span F1"
            if args.topk_average > 0
            else (
                "highest EMA-weight Dev exact-match micro span F1; ties keep earlier epoch"
                if args.ema_decay > 0.0
                else "highest dev exact-match micro span F1; ties keep earlier epoch"
            )
        ),
        "labels": label2id,
        "train_dev_test_examples": [len(train_examples), len(dev_examples), len(test_examples)],
        "physical_batch_size": args.batch_size,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "base_micro_batches_per_epoch": len(train_loader),
        "micro_batches_per_epoch": sum(micro_batches_schedule) / args.num_epochs,
        "micro_batches_schedule_min_max": [min(micro_batches_schedule), max(micro_batches_schedule)],
        "optimizer_updates_per_epoch": updates_per_epoch,
        "total_optimizer_steps": total_steps,
        "scheduler_total_steps": scheduler_total_steps,
        "parameters": {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": model.count_trainable_parameters(),
            "trainable_breakdown": breakdown,
        },
    })
    Path(args.output_dir, "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output_dir, "label2id.json").write_text(json.dumps(label2id, ensure_ascii=False, indent=2), encoding="utf-8")
    print("device", device)
    print("trainable_parameters", model.count_trainable_parameters())
    print("trainable_breakdown", breakdown)

    bert_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bert.")]
    task_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bert.")]
    optimizer_groups = []
    if bert_params:
        optimizer_groups.append({"params": bert_params, "lr": args.bert_learning_rate, "weight_decay": args.weight_decay})
    if task_params:
        optimizer_groups.append({"params": task_params, "lr": args.task_learning_rate, "weight_decay": args.weight_decay})
    optimizer = AdamW(optimizer_groups)
    warmup_steps = int(scheduler_total_steps * args.warmup_ratio)
    scheduler = None
    if args.lr_scheduler == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, scheduler_total_steps
        )
    elif args.plateau_patience < 1:
        raise ValueError("plateau_patience must be >= 1")
    plateau_lrs = [args.task_learning_rate] + [
        float(value.strip()) for value in args.plateau_lr_values.split(",") if value.strip()
    ]
    plateau_stage = 0
    plateau_bad_epochs = 0
    if args.lr_scheduler == "dev_plateau" and warmup_steps > 0:
        for group in optimizer.param_groups:
            group["lr"] = 0.0
    best_f1 = -1.0
    best_path = Path(args.output_dir, "best_model.pt")
    history_path = Path(args.output_dir, "train_history.jsonl")
    if history_path.exists():
        history_path.unlink()

    global_optimizer_step = 0
    trainable_named_parameters = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    ema_shadow = None
    if args.ema_decay > 0.0:
        ema_shadow = {
            name: parameter.detach().clone()
            for name, parameter in trainable_named_parameters.items()
        }
    topk_dir = Path(args.output_dir, "topk_checkpoints")
    topk_entries = []
    if args.topk_average > 0:
        topk_dir.mkdir(parents=True, exist_ok=True)

    def apply_trainable_state(state):
        with torch.no_grad():
            for name, tensor in state.items():
                trainable_named_parameters[name].copy_(tensor.to(device))

    def snapshot_trainable_state(to_cpu=True):
        return {
            name: (parameter.detach().cpu().clone() if to_cpu else parameter.detach().clone())
            for name, parameter in trainable_named_parameters.items()
        }

    def evaluate_with_optional_ema(loader):
        if ema_shadow is None:
            return evaluate(model, loader, id2label, device)
        backup = snapshot_trainable_state(to_cpu=False)
        apply_trainable_state(ema_shadow)
        metrics = evaluate(model, loader, id2label, device)
        apply_trainable_state(backup)
        return metrics
    train_start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.num_epochs + 1):
        epoch_start_time = time.time()
        micro_batches_per_epoch = micro_batches_schedule[epoch - 1]
        if args.ranking_lambda_warmup_ratio > 0.0:
            ranking_ramp_epochs = max(1, round(args.num_epochs * args.ranking_lambda_warmup_ratio))
            model.ranking_lambda = args.ranking_lambda * min(1.0, epoch / ranking_ramp_epochs)
        else:
            model.ranking_lambda = args.ranking_lambda
        train_dataset.set_epoch(epoch)
        model.train()
        totals = {"loss": 0.0, "entity": 0.0, "ranking": 0.0, "gate": 0.0}
        optimizer.zero_grad(set_to_none=True)
        micro_step = 0
        progress = tqdm(total=micro_batches_per_epoch, desc=f"epoch {epoch}/{args.num_epochs}")
        while micro_step < micro_batches_per_epoch:
            for batch in train_loader:
                if micro_step >= micro_batches_per_epoch:
                    break
                micro_step += 1
                progress.update(1)
                tensor_keys = [
                    "input_ids", "attention_mask", "token_type_ids", "span_starts", "span_ends",
                    "span_labels", "span_mask", "entity_loss_mask", "ranking_pos_indices", "ranking_neg_indices",
                    "ranking_type_ids", "ranking_mask", "structured_targets", "structured_masks",
                ]
                output = model(**{key: batch[key].to(device) for key in tensor_keys})
                (output["loss"] / args.gradient_accumulation_steps).backward()
                should_update = (
                    micro_step % args.gradient_accumulation_steps == 0
                    or micro_step == micro_batches_per_epoch
                )
                if should_update:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    if ema_shadow is not None:
                        with torch.no_grad():
                            for name, parameter in trainable_named_parameters.items():
                                ema_shadow[name].mul_(args.ema_decay).add_(
                                    parameter.detach(), alpha=1.0 - args.ema_decay
                                )
                    optimizer.zero_grad(set_to_none=True)
                    global_optimizer_step += 1
                    if args.lr_scheduler == "linear":
                        scheduler.step()
                    elif global_optimizer_step <= warmup_steps and warmup_steps > 0:
                        warmup_scale = global_optimizer_step / warmup_steps
                        for group in optimizer.param_groups:
                            group["lr"] = args.task_learning_rate * warmup_scale
                totals["loss"] += output["loss"].item()
                totals["entity"] += output["entity_loss"].item()
                totals["ranking"] += output["ranking_loss"].item()
                totals["gate"] += output["gate_loss"].item()
        progress.close()
        dev_metrics = evaluate_with_optional_ema(dev_loader)
        lr_reduction_event = None
        if args.lr_scheduler == "dev_plateau":
            if dev_metrics["f1"] > best_f1:
                plateau_bad_epochs = 0
            else:
                plateau_bad_epochs += 1
            if (
                global_optimizer_step >= warmup_steps
                and plateau_bad_epochs >= args.plateau_patience
                and plateau_stage + 1 < len(plateau_lrs)
            ):
                plateau_stage += 1
                new_lr = plateau_lrs[plateau_stage]
                for group in optimizer.param_groups:
                    group["lr"] = new_lr
                plateau_bad_epochs = 0
                lr_reduction_event = new_lr
        steps = max(1, micro_batches_per_epoch)
        row = {
            "epoch": epoch,
            "optimizer_step": global_optimizer_step,
            "learning_rate": [group["lr"] for group in optimizer.param_groups],
            "lr_reduction_event": lr_reduction_event,
            "epoch_seconds": time.time() - epoch_start_time,
            "hard_negative_fraction": train_dataset.current_hard_fraction,
            "ranking_pair_fraction": train_dataset.current_ranking_pair_fraction,
            "ranking_lambda": model.ranking_lambda,
            "train_loss": totals["loss"] / steps,
            "entity_loss": totals["entity"] / steps,
            "ranking_loss": totals["ranking"] / steps,
            "gate_loss": totals["gate"] / steps,
            "type_margins": model.type_margins().detach().cpu().tolist(),
            "dev": dev_metrics,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
        if dev_metrics["f1"] > best_f1:
            best_f1 = dev_metrics["f1"]
            backup = None
            if ema_shadow is not None:
                backup = snapshot_trainable_state(to_cpu=False)
                apply_trainable_state(ema_shadow)
            torch.save({
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "label2id": label2id,
                "dev_metrics": dev_metrics,
                "epoch": epoch,
            }, best_path)
            if backup is not None:
                apply_trainable_state(backup)
            Path(args.output_dir, "best_metrics.json").write_text(json.dumps(dev_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.topk_average > 0:
            candidate_key = (dev_metrics["f1"], epoch)
            should_keep = (
                len(topk_entries) < args.topk_average
                or candidate_key[0] > topk_entries[-1][0]
            )
            if should_keep:
                checkpoint_path = topk_dir / f"epoch_{epoch:03d}_trainable.pt"
                torch.save(snapshot_trainable_state(), checkpoint_path)
                topk_entries.append((dev_metrics["f1"], epoch, checkpoint_path))
                topk_entries.sort(key=lambda item: (-item[0], item[1]))
                while len(topk_entries) > args.topk_average:
                    _, _, stale_path = topk_entries.pop()
                    stale_path.unlink(missing_ok=True)

    if args.topk_average > 0:
        candidates = []
        for k in (3, 5):
            if k > len(topk_entries):
                continue
            states = [torch.load(path, map_location="cpu") for _, _, path in topk_entries[:k]]
            averaged = {}
            for name in states[0]:
                tensors = [state[name] for state in states]
                if torch.is_floating_point(tensors[0]):
                    averaged[name] = torch.stack(tensors).mean(dim=0)
                else:
                    averaged[name] = tensors[0]
            apply_trainable_state(averaged)
            metrics = evaluate(model, dev_loader, id2label, device)
            candidates.append((metrics["f1"], k, metrics, averaged))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        _, selected_k, selected_metrics, selected_state = candidates[0]
        apply_trainable_state(selected_state)
        torch.save({
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "label2id": label2id,
            "dev_metrics": selected_metrics,
            "epoch": f"top_{selected_k}_average",
            "source_epochs": [epoch for _, epoch, _ in topk_entries[:selected_k]],
        }, best_path)
        Path(args.output_dir, "topk_average_selection.json").write_text(
            json.dumps({
                "selected_k": selected_k,
                "selected_dev": selected_metrics,
                "candidates": [
                    {"k": k, "dev": metrics, "source_epochs": [epoch for _, epoch, _ in topk_entries[:k]]}
                    for _, k, metrics, _ in candidates
                ],
            }, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        Path(args.output_dir, "best_metrics.json").write_text(
            json.dumps(selected_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    dev_prediction = Path(args.output_dir, "ent_pred_dev.json")
    test_prediction = Path(args.output_dir, "ent_pred_test.json")
    dev_scores = Path(args.output_dir, "ent_pred_dev_scores.json")
    test_scores = Path(args.output_dir, "ent_pred_test_scores.json")
    write_pure_predictions(data_dir / "dev.json", str(dev_prediction), predict_span_map(model, dev_loader, id2label, device))
    write_pure_predictions(data_dir / "test.json", str(test_prediction), predict_span_map(model, test_loader, id2label, device))
    write_span_scores(data_dir / "dev.json", str(dev_scores), predict_span_scores(model, dev_loader, id2label, device))
    write_span_scores(data_dir / "test.json", str(test_scores), predict_span_scores(model, test_loader, id2label, device))
    test_metrics = pure_evaluate_file(str(test_prediction))
    test_metrics["direct_eval"] = evaluate(model, test_loader, id2label, device)
    test_metrics["best_epoch"] = checkpoint["epoch"]
    test_metrics["type_margins"] = model.type_margins().detach().cpu().tolist()
    Path(args.output_dir, "test_metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    runtime = {
        "total_train_seconds": time.time() - train_start_time,
        "optimizer_steps": global_optimizer_step,
        "updates_per_epoch": updates_per_epoch,
        "physical_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    Path(args.output_dir, "runtime_stats.json").write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("test", json.dumps(test_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
