# Unified Data Processing

The shared format is PURE-style JSONL. All entity and relation offsets are
zero-based, document-level and inclusive.

```bash
python -m modules.data_processing.validate modules/dataset/test.jsonl --expect-test
```

`pipeline.py` provides text-to-record, SBCHA-to-HOC, and HOC-to-graph
conversions. `schema.py` is the single source of truth for entity labels,
relation labels and directional HAZOP constraints.

原文入口仅处理单句。HOC 保留 PURE 五元组，并在对应的 `predicted_relation_scores` 项中记录 `head_type` 和 `tail_type`。同一五元组的多条预测按出现顺序与分数项一一对应。转换旧记录时，按同句实体及关系允许的类型对确定端点。如果候选数量不是一，转换会报告记录号、句号、关系坐标和候选类型。
