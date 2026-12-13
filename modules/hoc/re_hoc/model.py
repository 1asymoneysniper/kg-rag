import torch
from torch import nn
from transformers import AutoModel

from .data import entity_type_ids
from .schema import ENTITY_TYPES, RELATION_TYPES


class PairGraphLayer(nn.Module):
    """Message passing between candidate pairs that share an entity span."""

    def __init__(self, hidden_size, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_size, heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pair_states, endpoints):
        if pair_states.size(0) == 0:
            return pair_states
        # Self edges guarantee at least one finite attention target per row.
        shared = (
            (endpoints[:, None, 0] == endpoints[None, :, 0])
            | (endpoints[:, None, 0] == endpoints[None, :, 1])
            | (endpoints[:, None, 1] == endpoints[None, :, 0])
            | (endpoints[:, None, 1] == endpoints[None, :, 1])
        )
        mask = torch.zeros(shared.shape, device=pair_states.device,
                           dtype=pair_states.dtype)
        mask.masked_fill_(~shared, float("-inf"))
        attended, _ = self.attention(
            pair_states.unsqueeze(0), pair_states.unsqueeze(0),
            pair_states.unsqueeze(0), attn_mask=mask, need_weights=False
        )
        pair_states = self.norm1(pair_states + self.dropout(attended.squeeze(0)))
        return self.norm2(pair_states + self.dropout(self.ffn(pair_states)))


class REHOCModel(nn.Module):
    """SBCHA-span relation classifier with overlap-aware pair graph reasoning."""

    def __init__(self, encoder_path, pair_hidden_size=256, type_embedding_size=32,
                 width_embedding_size=32, distance_embedding_size=32,
                 graph_layers=2, graph_heads=4, dropout=0.2,
                 freeze_encoder=False, use_span_gate=False,
                 span_gate_lambda=0.2, ranking_loss_weight=0.0,
                 ranking_margin=0.5, context_pooling="mean", focal_gamma=0.0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        self.use_span_gate = use_span_gate
        self.span_gate_lambda = span_gate_lambda
        self.ranking_loss_weight = ranking_loss_weight
        self.ranking_margin = ranking_margin
        self.context_pooling = context_pooling
        self.focal_gamma = focal_gamma
        encoder_size = self.encoder.config.hidden_size
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
        self.type_embedding = nn.Embedding(len(ENTITY_TYPES), type_embedding_size)
        self.width_embedding = nn.Embedding(35, width_embedding_size)
        self.distance_embedding = nn.Embedding(257, distance_embedding_size)
        self.direction_embedding = nn.Embedding(2, 8)
        entity_input_size = encoder_size * 3 + type_embedding_size + width_embedding_size + 1
        self.entity_projection = nn.Sequential(
            nn.Linear(entity_input_size, pair_hidden_size),
            nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(pair_hidden_size),
        )
        self.reliability_head = nn.Linear(pair_hidden_size, 1) if use_span_gate else None
        self.context_query = (
            nn.Linear(pair_hidden_size * 2, encoder_size)
            if context_pooling == "attentive" else None
        )
        pair_input_size = pair_hidden_size * 4 + encoder_size + distance_embedding_size + 8
        self.pair_projection = nn.Sequential(
            nn.Linear(pair_input_size, pair_hidden_size),
            nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(pair_hidden_size),
        )
        self.graph = nn.ModuleList([
            PairGraphLayer(pair_hidden_size, graph_heads, dropout)
            for _ in range(graph_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(pair_hidden_size, pair_hidden_size),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(pair_hidden_size, len(RELATION_TYPES)),
        )

    @staticmethod
    def _mean(sequence, start, end):
        return sequence[start:end + 1].mean(dim=0)

    def _document_logits(self, sequence, item):
        device = sequence.device
        entities = item["entities"]
        spans = item["subword_spans"]
        if not entities:
            return sequence.new_zeros((0, len(RELATION_TYPES))), sequence.new_zeros((0,))
        types = self.type_embedding(entity_type_ids(entities, device))
        widths = torch.tensor(
            [min(34, entity.end - entity.start + 1) for entity in entities],
            dtype=torch.long, device=device,
        )
        width_vectors = self.width_embedding(widths)
        scores = torch.tensor(
            [entity.score for entity in entities], dtype=sequence.dtype, device=device
        ).unsqueeze(-1)
        span_vectors = []
        for (start, end), type_vector, width_vector, score in zip(
                spans, types, width_vectors, scores):
            raw = torch.cat([
                sequence[start], sequence[end], self._mean(sequence, start, end),
                type_vector, width_vector, score,
            ])
            span_vectors.append(self.entity_projection(raw))
        span_vectors = torch.stack(span_vectors)
        reliability_logits = (
            self.reliability_head(span_vectors).squeeze(-1)
            if self.use_span_gate else sequence.new_zeros((len(entities),))
        )
        if not item["candidates"]:
            return sequence.new_zeros((0, len(RELATION_TYPES))), reliability_logits

        pair_vectors, endpoints = [], []
        for candidate in item["candidates"]:
            hi, ti = candidate["head"], candidate["tail"]
            head, tail = span_vectors[hi], span_vectors[ti]
            hs, he = spans[hi]
            ts, te = spans[ti]
            context_start, context_end = min(hs, ts), max(he, te)
            context_tokens = sequence[context_start:context_end + 1]
            if self.context_pooling == "attentive":
                query = self.context_query(torch.cat([head, tail]))
                attention = torch.softmax(
                    context_tokens @ query / (query.size(0) ** 0.5), dim=0
                )
                context = (attention.unsqueeze(-1) * context_tokens).sum(dim=0)
            else:
                context = context_tokens.mean(dim=0)
            distance = entities[ti].start - entities[hi].end
            distance_id = max(-128, min(128, distance)) + 128
            direction_id = 0 if entities[hi].start <= entities[ti].start else 1
            pair_vectors.append(self.pair_projection(torch.cat([
                head, tail, head * tail, torch.abs(head - tail), context,
                self.distance_embedding(torch.tensor(distance_id, device=device)),
                self.direction_embedding(torch.tensor(direction_id, device=device)),
            ])))
            endpoints.append((hi, ti))
        pair_states = torch.stack(pair_vectors)
        endpoint_tensor = torch.tensor(endpoints, dtype=torch.long, device=device)
        for layer in self.graph:
            pair_states = layer(pair_states, endpoint_tensor)
        logits = self.classifier(pair_states)
        if self.use_span_gate:
            # A candidate receives positive-relation evidence only when both
            # endpoint spans are estimated to be reliable. No tuned decoding
            # threshold is introduced; final prediction remains argmax.
            log_gate = (
                nn.functional.logsigmoid(reliability_logits[endpoint_tensor[:, 0]])
                + nn.functional.logsigmoid(reliability_logits[endpoint_tensor[:, 1]])
            )
            logits[:, 1:] = logits[:, 1:] + log_gate.unsqueeze(-1)

        # Domain constraints are enforced after contextual reasoning so illegal
        # labels cannot survive solely because of lexical correlation.
        legal = torch.zeros_like(logits, dtype=torch.bool)
        for row, candidate in enumerate(item["candidates"]):
            legal[row, candidate["allowed"]] = True
        return logits.masked_fill(~legal, -1e4), reliability_logits

    def _hard_negative_ranking_loss(self, logits, item):
        """Rank each gold edge above the hardest compatible edge sharing an endpoint."""
        if self.ranking_loss_weight <= 0 or not item["candidates"]:
            return None
        losses = []
        for positive_index, positive in enumerate(item["candidates"]):
            relation_id = positive["label"]
            if relation_id == 0:
                continue
            negative_scores = []
            for negative_index, negative in enumerate(item["candidates"]):
                if negative["label"] != 0 or relation_id not in negative["allowed"]:
                    continue
                if (negative["head"] != positive["head"]
                        and negative["tail"] != positive["tail"]):
                    continue
                negative_scores.append(
                    logits[negative_index, relation_id] - logits[negative_index, 0]
                )
            if not negative_scores:
                continue
            positive_score = logits[positive_index, relation_id] - logits[positive_index, 0]
            hardest_negative = torch.stack(negative_scores).max()
            losses.append(nn.functional.softplus(
                self.ranking_margin - positive_score + hardest_negative
            ))
        return torch.stack(losses).mean() if losses else None

    def forward(self, input_ids, attention_mask, items, class_weights=None):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        all_logits, labels = [], []
        all_reliability_logits, reliability_targets = [], []
        ranking_losses = []
        for batch_index, item in enumerate(items):
            logits, reliability_logits = self._document_logits(
                encoded.last_hidden_state[batch_index], item
            )
            all_logits.append(logits)
            ranking_loss = self._hard_negative_ranking_loss(logits, item)
            if ranking_loss is not None:
                ranking_losses.append(ranking_loss)
            if self.use_span_gate and reliability_logits.numel():
                all_reliability_logits.append(reliability_logits)
                reliability_targets.extend(entity.reliability for entity in item["entities"])
            labels.extend(candidate["label"] for candidate in item["candidates"])
        non_empty = [value for value in all_logits if value.numel()]
        flat_logits = torch.cat(non_empty) if non_empty else encoded.last_hidden_state.new_zeros(
            (0, len(RELATION_TYPES))
        )
        loss = None
        relation_loss = None
        reliability_loss = None
        ranking_loss = None
        if labels:
            target = torch.tensor(labels, dtype=torch.long, device=input_ids.device)
            per_candidate_loss = nn.functional.cross_entropy(
                flat_logits, target, weight=class_weights, reduction="none"
            )
            if self.focal_gamma > 0:
                probabilities = nn.functional.softmax(flat_logits, dim=-1)
                target_probability = probabilities.gather(1, target.unsqueeze(1)).squeeze(1)
                per_candidate_loss = (
                    (1.0 - target_probability).pow(self.focal_gamma) * per_candidate_loss
                )
            relation_loss = per_candidate_loss.mean()
            loss = relation_loss
        if self.use_span_gate and reliability_targets:
            reliability_loss = nn.functional.binary_cross_entropy_with_logits(
                torch.cat(all_reliability_logits),
                torch.tensor(reliability_targets, dtype=encoded.last_hidden_state.dtype,
                             device=input_ids.device),
            )
            loss = self.span_gate_lambda * reliability_loss if loss is None else (
                loss + self.span_gate_lambda * reliability_loss
            )
        if ranking_losses:
            ranking_loss = torch.stack(ranking_losses).mean()
            loss = self.ranking_loss_weight * ranking_loss if loss is None else (
                loss + self.ranking_loss_weight * ranking_loss
            )
        return {"loss": loss, "relation_loss": relation_loss,
                "reliability_loss": reliability_loss,
                "ranking_loss": ranking_loss, "logits": all_logits}
