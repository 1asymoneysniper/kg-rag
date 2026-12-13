import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup



def evaluate_pure_ner_file(path):
    """Exact-match micro NER evaluation for sentence-aligned PURE JSONL."""
    gold_total = pred_total = matched = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            document = json.loads(line)
            gold_lists = document.get("ner", [[] for _ in document.get("sentences", [])])
            predicted_lists = document.get(
                "predicted_ner", [[] for _ in document.get("sentences", [])]
            )
            for gold, predicted in zip(gold_lists, predicted_lists):
                gold_set = {tuple(item) for item in gold}
                predicted_set = {tuple(item) for item in predicted}
                gold_total += len(gold_set)
                pred_total += len(predicted_set)
                matched += len(gold_set & predicted_set)
    precision = matched / pred_total if pred_total else 0.0
    recall = matched / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gold": gold_total,
        "pred": pred_total,
        "tp": matched,
    }


@dataclass
class SpanExample:
    guid: str
    tokens: List[str]
    spans: List[Tuple[int, int, str]]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_pure_json(path: Path) -> List[SpanExample]:
    examples = []
    with path.open("r", encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_key = doc.get("doc_key", str(doc_idx))
            sentences = doc["sentences"]
            ner_lists = doc.get("ner", [[] for _ in sentences])
            starts, cursor = [], 0
            for sent in sentences:
                starts.append(cursor)
                cursor += len(sent)
            for sent_idx, tokens in enumerate(sentences):
                sent_start = starts[sent_idx]
                spans = []
                for ent in ner_lists[sent_idx]:
                    start = int(ent[0]) - sent_start
                    end = int(ent[1]) - sent_start
                    label = str(ent[2])
                    if start < 0 or end >= len(tokens) or start > end:
                        raise ValueError(f"Invalid span {ent} in {path}, doc={doc_key}, sentence={sent_idx}")
                    spans.append((start, end, label))
                examples.append(SpanExample(f"{doc_key}-{sent_idx}", list(tokens), spans))
    return examples


def build_label_maps(examples: List[SpanExample]):
    labels = sorted({label for ex in examples for _, _, label in ex.spans})
    id2label = {0: "O"}
    for i, label in enumerate(labels, 1):
        id2label[i] = label
    label2id = {v: k for k, v in id2label.items()}
    return label2id, id2label


class SpanDataset(Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length=256, max_span_width=30, neg_ratio=3, train=True):
        self.examples = examples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.max_span_width = max_span_width
        self.neg_ratio = neg_ratio
        self.train = train

    def __len__(self):
        return len(self.examples)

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

        pos = {(s, e): self.label2id[label] for s, e, label in ex.spans}
        start_labels = [0] * len(enc["input_ids"])
        end_labels = [0] * len(enc["input_ids"])
        for s, e, _ in ex.spans:
            if s in first_tok and e in last_tok:
                start_labels[first_tok[s]] = 1
                end_labels[last_tok[e]] = 1
        valid_words = sorted(first_tok)
        valid_word_set = set(valid_words)
        candidates = []
        for start in valid_words:
            max_end = min(start + self.max_span_width - 1, len(ex.tokens) - 1)
            for end in range(start, max_end + 1):
                if end not in valid_word_set:
                    continue
                label_id = pos.get((start, end), 0)
                candidates.append((start, end, first_tok[start], last_tok[end], label_id))

        positives = [x for x in candidates if x[4] != 0]
        negatives = [x for x in candidates if x[4] == 0]
        if self.train and self.neg_ratio >= 0:
            keep = min(len(negatives), max(len(positives) * self.neg_ratio, 20))
            negatives = random.sample(negatives, keep) if keep < len(negatives) else negatives
        selected = positives + negatives
        random.shuffle(selected)
        if not selected:
            selected = [(0, 0, 0, 0, 0)]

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
            "start_labels": start_labels,
            "end_labels": end_labels,
            "gold_spans": ex.spans,
        }


def collate_span(batch):
    max_len = max(len(x["input_ids"]) for x in batch)
    max_spans = max(len(x["span_labels"]) for x in batch)
    out = {"guid": [], "tokens": [], "gold_spans": []}
    for key in ["input_ids", "attention_mask", "token_type_ids"]:
        out[key] = []
    for key in ["span_word_starts", "span_word_ends", "span_starts", "span_ends", "span_labels", "span_mask", "start_labels", "end_labels"]:
        out[key] = []
    for item in batch:
        pad = max_len - len(item["input_ids"])
        out["guid"].append(item["guid"])
        out["tokens"].append(item["tokens"])
        out["gold_spans"].append(item["gold_spans"])
        out["input_ids"].append(item["input_ids"] + [0] * pad)
        out["attention_mask"].append(item["attention_mask"] + [0] * pad)
        out["token_type_ids"].append(item["token_type_ids"] + [0] * pad)
        out["start_labels"].append(item["start_labels"] + [0] * pad)
        out["end_labels"].append(item["end_labels"] + [0] * pad)
        span_pad = max_spans - len(item["span_labels"])
        for key in ["span_word_starts", "span_word_ends", "span_starts", "span_ends", "span_labels"]:
            out[key].append(item[key] + [0] * span_pad)
        out["span_mask"].append([1] * len(item["span_labels"]) + [0] * span_pad)
    for key in ["input_ids", "attention_mask", "token_type_ids", "span_word_starts", "span_word_ends", "span_starts", "span_ends", "span_labels", "span_mask", "start_labels", "end_labels"]:
        out[key] = torch.tensor(out[key], dtype=torch.long)
    return out


class HoulsbyAdapter(nn.Module):
    """Houlsby et al. bottleneck adapter (official init and activation)."""

    def __init__(self, hidden_size: int, bottleneck_size: int, init_scale: float = 1e-3):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck_size)
        self.activation = nn.GELU(approximate="tanh")
        self.up = nn.Linear(bottleneck_size, hidden_size)
        nn.init.trunc_normal_(
            self.down.weight, std=init_scale, a=-2 * init_scale, b=2 * init_scale
        )
        nn.init.zeros_(self.down.bias)
        nn.init.trunc_normal_(
            self.up.weight, std=init_scale, a=-2 * init_scale, b=2 * init_scale
        )
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden_states):
        return hidden_states + self.up(self.activation(self.down(hidden_states)))


class HoulsbyBertOutput(nn.Module):
    """Projection -> adapter -> BERT residual -> task-specific LayerNorm."""

    def __init__(self, original, hidden_size: int, adapter_size: int, init_scale: float):
        super().__init__()
        self.dense = original.dense
        self.dropout = original.dropout
        self.adapter = HoulsbyAdapter(hidden_size, adapter_size, init_scale)
        self.LayerNorm = original.LayerNorm

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.adapter(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class HoulsbySpanForNer(nn.Module):
    def __init__(self, bert_dir, num_labels, adapter_size=128, dropout=0.1, use_mean_pool=False, contrastive_lambda=0.0, contrastive_margin=0.4, loss_type="ce", focal_gamma=2.0, boundary_lambda=0.0, adapter_init_scale=1e-3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_dir)
        hidden = self.bert.config.hidden_size
        for layer in self.bert.encoder.layer:
            layer.attention.output = HoulsbyBertOutput(
                layer.attention.output, hidden, adapter_size, adapter_init_scale
            )
            layer.output = HoulsbyBertOutput(
                layer.output, hidden, adapter_size, adapter_init_scale
            )
        self.freeze_pretrained_bert()
        self.use_mean_pool = use_mean_pool
        self.contrastive_lambda = contrastive_lambda
        self.contrastive_margin = contrastive_margin
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.boundary_lambda = boundary_lambda
        self.width_embedding = nn.Embedding(64, 64)
        span_dim = hidden * 3 + 64 if use_mean_pool else hidden * 2 + 64
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(span_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )
        if boundary_lambda > 0:
            self.start_classifier = nn.Linear(hidden, 2)
            self.end_classifier = nn.Linear(hidden, 2)

    def freeze_pretrained_bert(self):
        for param in self.bert.parameters():
            param.requires_grad = False
        for name, param in self.bert.named_parameters():
            if ".adapter." in name or ".LayerNorm." in name:
                param.requires_grad = True

    def forward(self, input_ids, attention_mask, token_type_ids, span_starts, span_ends, span_labels=None, span_mask=None, start_labels=None, end_labels=None):
        enc = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        sequence = enc.last_hidden_state
        batch_index = torch.arange(sequence.size(0), device=sequence.device).unsqueeze(1)
        start_repr = sequence[batch_index, span_starts]
        end_repr = sequence[batch_index, span_ends]
        widths = (span_ends - span_starts).clamp(min=0, max=63)
        width_repr = self.width_embedding(widths)
        pieces = [start_repr, end_repr]
        if self.use_mean_pool:
            span_widths = (span_ends - span_starts + 1).clamp(min=1).unsqueeze(-1).to(sequence.dtype)
            padded_cumsum = torch.cat([torch.zeros(sequence.size(0), 1, sequence.size(-1), device=sequence.device, dtype=sequence.dtype), sequence.cumsum(dim=1)], dim=1)
            pooled = (padded_cumsum[batch_index, span_ends + 1] - padded_cumsum[batch_index, span_starts]) / span_widths
            pieces.append(pooled)
        pieces.append(width_repr)
        span_repr = torch.cat(pieces, dim=-1)
        logits = self.classifier(self.dropout(span_repr))
        out = {"logits": logits}
        if span_labels is not None:
            active = span_mask.bool().view(-1)
            active_logits = logits.view(-1, logits.size(-1))[active]
            active_labels = span_labels.view(-1)[active]
            if self.loss_type == "focal":
                ce_loss = nn.functional.cross_entropy(active_logits, active_labels, reduction="none")
                pt = torch.exp(-ce_loss)
                loss = ((1 - pt) ** self.focal_gamma * ce_loss).mean()
            else:
                loss = nn.functional.cross_entropy(active_logits, active_labels)
            if self.boundary_lambda > 0 and start_labels is not None and end_labels is not None:
                start_logits = self.start_classifier(self.dropout(sequence))
                end_logits = self.end_classifier(self.dropout(sequence))
                out["start_logits"] = start_logits
                out["end_logits"] = end_logits
                token_active = attention_mask.bool().view(-1)
                start_loss = nn.functional.cross_entropy(start_logits.view(-1, 2)[token_active], start_labels.view(-1)[token_active])
                end_loss = nn.functional.cross_entropy(end_logits.view(-1, 2)[token_active], end_labels.view(-1)[token_active])
                loss = loss + self.boundary_lambda * (start_loss + end_loss)
                out["start_loss"] = start_loss
                out["end_loss"] = end_loss
            if self.contrastive_lambda > 0:
                contrastive = self.contrastive_loss(span_repr, span_labels, span_mask)
                loss = loss + self.contrastive_lambda * contrastive
                out["contrastive_loss"] = contrastive
            out["loss"] = loss
        return out

    def contrastive_loss(self, span_repr, span_labels, span_mask):
        active = span_mask.bool().view(-1)
        labels = span_labels.view(-1)[active]
        reps = nn.functional.normalize(span_repr.view(-1, span_repr.size(-1))[active], dim=-1)
        positive_labels = sorted([int(x) for x in labels.unique().tolist() if int(x) != 0])
        if not positive_labels:
            return reps.new_tensor(0.0)
        prototypes = []
        proto_labels = []
        for label in positive_labels:
            mask = labels == label
            if mask.any():
                prototypes.append(nn.functional.normalize(reps[mask].mean(dim=0), dim=0))
                proto_labels.append(label)
        if not prototypes:
            return reps.new_tensor(0.0)
        prototypes = torch.stack(prototypes, dim=0)
        sims = reps @ prototypes.t()
        losses = []
        for idx, label in enumerate(labels.tolist()):
            if label == 0:
                losses.append(torch.relu(sims[idx].max() - self.contrastive_margin))
            elif label in proto_labels:
                proto_idx = proto_labels.index(label)
                losses.append(1.0 - sims[idx, proto_idx])
        return torch.stack(losses).mean() if losses else reps.new_tensor(0.0)

    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_parameter_breakdown(self):
        groups = {"adapters": 0, "layer_norms": 0, "span_head": 0, "unexpected_bert": 0}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if ".adapter." in name:
                groups["adapters"] += parameter.numel()
            elif name.startswith("bert.") and ".LayerNorm." in name:
                groups["layer_norms"] += parameter.numel()
            elif name.startswith("bert."):
                groups["unexpected_bert"] += parameter.numel()
            else:
                groups["span_head"] += parameter.numel()
        return groups


@torch.no_grad()
def evaluate(model, loader, id2label, device):
    model.eval()
    gold_all, pred_all = set(), set()
    total_loss, steps = 0.0, 0
    for batch in tqdm(loader, desc="eval", leave=False):
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            span_starts=batch["span_starts"].to(device),
            span_ends=batch["span_ends"].to(device),
            span_labels=batch["span_labels"].to(device),
            span_mask=batch["span_mask"].to(device),
            start_labels=batch["start_labels"].to(device),
            end_labels=batch["end_labels"].to(device),
        )
        total_loss += outputs["loss"].item()
        steps += 1
        pred_ids = outputs["logits"].argmax(dim=-1).cpu()
        span_mask = batch["span_mask"].bool().cpu()
        for i, guid in enumerate(batch["guid"]):
            for s, e, label in batch["gold_spans"][i]:
                gold_all.add((guid, s, e, label))
            for j in range(pred_ids.size(1)):
                if not span_mask[i, j]:
                    continue
                pred_id = int(pred_ids[i, j])
                if pred_id == 0:
                    continue
                pred_all.add((guid, int(batch["span_word_starts"][i, j]), int(batch["span_word_ends"][i, j]), id2label[pred_id]))
    tp = len(gold_all & pred_all)
    precision = tp / len(pred_all) if pred_all else 0.0
    recall = tp / len(gold_all) if gold_all else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"loss": total_loss / max(1, steps), "precision": precision, "recall": recall, "f1": f1, "gold": len(gold_all), "pred": len(pred_all), "tp": tp}


@torch.no_grad()
def predict_span_map(model, loader, id2label, device):
    model.eval()
    pred_by_guid = {}
    for batch in tqdm(loader, desc="predict", leave=False):
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            span_starts=batch["span_starts"].to(device),
            span_ends=batch["span_ends"].to(device),
        )
        pred_ids = outputs["logits"].argmax(dim=-1).cpu()
        span_mask = batch["span_mask"].bool().cpu()
        for i, guid in enumerate(batch["guid"]):
            preds = []
            for j in range(pred_ids.size(1)):
                if not span_mask[i, j]:
                    continue
                pred_id = int(pred_ids[i, j])
                if pred_id == 0:
                    continue
                preds.append([int(batch["span_word_starts"][i, j]), int(batch["span_word_ends"][i, j]), id2label[pred_id]])
            pred_by_guid[guid] = preds
    return pred_by_guid


@torch.no_grad()
def predict_span_scores(model, loader, id2label, device):
    model.eval()
    pred_by_guid = {}
    for batch in tqdm(loader, desc="score", leave=False):
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            span_starts=batch["span_starts"].to(device),
            span_ends=batch["span_ends"].to(device),
        )
        logits = outputs["logits"].cpu()
        pred_ids = logits.argmax(dim=-1)
        span_mask = batch["span_mask"].bool().cpu()
        for i, guid in enumerate(batch["guid"]):
            records = []
            for j in range(pred_ids.size(1)):
                if not span_mask[i, j]:
                    continue
                pred_id = int(pred_ids[i, j])
                if pred_id == 0:
                    continue
                score = float(logits[i, j, pred_id] - logits[i, j, 0])
                records.append(
                    {
                        "start": int(batch["span_word_starts"][i, j]),
                        "end": int(batch["span_word_ends"][i, j]),
                        "label": id2label[pred_id],
                        "score": score,
                    }
                )
            pred_by_guid[guid] = records
    return pred_by_guid


def write_span_scores(source_path: Path, output_path: str, scores_by_guid):
    docs = []
    with source_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc["predicted_ner_scores"] = []
            for sent_idx in range(len(doc["sentences"])):
                guid = f"{doc['doc_key']}-{sent_idx}"
                doc["predicted_ner_scores"].append(scores_by_guid.get(guid, []))
            docs.append(doc)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(doc, ensure_ascii=False) for doc in docs))


def write_pure_predictions(source_path: Path, output_path: str, pred_by_guid):
    docs = []
    with source_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc["predicted_ner"] = []
            doc["predicted_relations"] = []
            for sent_idx in range(len(doc["sentences"])):
                guid = f"{doc['doc_key']}-{sent_idx}"
                doc["predicted_ner"].append(pred_by_guid.get(guid, []))
                doc["predicted_relations"].append([])
            docs.append(doc)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(doc, ensure_ascii=False) for doc in docs))


def pure_evaluate_file(prediction_path: str):
    return evaluate_pure_ner_file(prediction_path)


def parse_args():
    p = argparse.ArgumentParser(description="Train Houlsby-adapter BERT for nested Span NER")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--bert_dir", default="/root/autodl-tmp/models/bert-base-chinese")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--max_span_width", type=int, default=34)
    p.add_argument("--neg_ratio", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--num_epochs", type=int, default=150)
    p.add_argument("--task_learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--adapter_size", type=int, default=128)
    p.add_argument("--adapter_init_scale", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--use_mean_pool", action="store_true")
    p.add_argument("--contrastive_lambda", type=float, default=0.0)
    p.add_argument("--contrastive_margin", type=float, default=0.4)
    p.add_argument("--loss_type", choices=["ce", "focal"], default="ce")
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--boundary_lambda", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    train_ex = read_pure_json(Path(args.data_dir) / "train.json")
    dev_ex = read_pure_json(Path(args.data_dir) / "dev.json")
    test_ex = read_pure_json(Path(args.data_dir) / "test.json")
    label2id, id2label = build_label_maps(train_ex + dev_ex + test_ex)
    tokenizer = BertTokenizerFast.from_pretrained(args.bert_dir)
    with open(os.path.join(args.output_dir, "label2id.json"), "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    train_loader = DataLoader(SpanDataset(train_ex, tokenizer, label2id, args.max_length, args.max_span_width, args.neg_ratio, True), batch_size=args.batch_size, shuffle=True, collate_fn=collate_span)
    dev_loader = DataLoader(SpanDataset(dev_ex, tokenizer, label2id, args.max_length, args.max_span_width, -1, False), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_span)
    test_loader = DataLoader(SpanDataset(test_ex, tokenizer, label2id, args.max_length, args.max_span_width, -1, False), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_span)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HoulsbySpanForNer(
        args.bert_dir,
        len(label2id),
        args.adapter_size,
        args.dropout,
        args.use_mean_pool,
        args.contrastive_lambda,
        args.contrastive_margin,
        args.loss_type,
        args.focal_gamma,
        args.boundary_lambda,
        args.adapter_init_scale,
    ).to(device)
    breakdown = model.trainable_parameter_breakdown()
    if breakdown["unexpected_bert"] != 0:
        raise RuntimeError(f"Unexpected trainable pretrained-BERT parameters: {breakdown}")
    config = vars(args).copy()
    config.update({
        "model": "AdBERT-Houlsby-Span",
        "architecture": "two serial Houlsby adapters per BERT layer: after attention and FFN projections, before residual+LayerNorm",
        "adapter_activation": "GELU",
        "adapter_internal_dropout": 0.0,
        "pretrained_bert": "frozen except task-specific LayerNorm parameters, following Houlsby et al. (2019)",
        "decoder": "independent span argmax; emit every non-NIL candidate; no threshold; no NMS",
        "checkpoint_selection": "highest dev exact-match micro span F1; ties keep earlier epoch; no early stopping",
        "labels": label2id,
        "train_dev_test_examples": [len(train_ex), len(dev_ex), len(test_ex)],
        "parameters": {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": model.count_trainable_parameters(),
            "trainable_breakdown": breakdown,
        },
    })
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print("device", device)
    print("labels", label2id)
    print("train/dev/test", len(train_ex), len(dev_ex), len(test_ex))
    print("trainable_parameters", model.count_trainable_parameters())
    print("trainable_breakdown", breakdown)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.task_learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.num_epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)

    best_f1, best_path = -1.0, os.path.join(args.output_dir, "best_model.pt")
    history_path = Path(args.output_dir) / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.num_epochs}"):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
                span_starts=batch["span_starts"].to(device),
                span_ends=batch["span_ends"].to(device),
                span_labels=batch["span_labels"].to(device),
                span_mask=batch["span_mask"].to(device),
                start_labels=batch["start_labels"].to(device),
                end_labels=batch["end_labels"].to(device),
            )
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        dev_metrics = evaluate(model, dev_loader, id2label, device)
        print(f"epoch={epoch} train_loss={total_loss / max(1, len(train_loader)):.6f} dev={dev_metrics}")
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "epoch": epoch,
                "train_loss": total_loss / max(1, len(train_loader)),
                "dev": dev_metrics,
            }, ensure_ascii=False) + "\n")
        if dev_metrics["f1"] > best_f1:
            best_f1 = dev_metrics["f1"]
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "label2id": label2id, "dev_metrics": dev_metrics}, best_path)
            with open(os.path.join(args.output_dir, "best_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(dev_metrics, f, ensure_ascii=False, indent=2)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    dev_pred_path = os.path.join(args.output_dir, "ent_pred_dev.json")
    test_pred_path = os.path.join(args.output_dir, "ent_pred_test.json")
    dev_score_path = os.path.join(args.output_dir, "ent_pred_dev_scores.json")
    test_score_path = os.path.join(args.output_dir, "ent_pred_test_scores.json")
    write_pure_predictions(Path(args.data_dir) / "dev.json", dev_pred_path, predict_span_map(model, dev_loader, id2label, device))
    write_pure_predictions(Path(args.data_dir) / "test.json", test_pred_path, predict_span_map(model, test_loader, id2label, device))
    write_span_scores(Path(args.data_dir) / "dev.json", dev_score_path, predict_span_scores(model, dev_loader, id2label, device))
    write_span_scores(Path(args.data_dir) / "test.json", test_score_path, predict_span_scores(model, test_loader, id2label, device))
    test_metrics = pure_evaluate_file(test_pred_path)
    test_metrics["direct_eval"] = evaluate(model, test_loader, id2label, device)
    test_metrics["evaluator"] = "adbert.span_eval.evaluate_pure_ner_file"
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)
    print("test", test_metrics)


if __name__ == "__main__":
    main()
