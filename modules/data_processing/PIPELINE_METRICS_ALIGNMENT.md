# HAZOP Pipeline 关系抽取指标对齐规范

本文档用于 `/gpool/home/yingchenhao/adbert-new/re` 下所有关系抽取对比模型。任何结果进入论文主表前，必须按本规范统一评估。

## 1. 比较对象

主表比较的是**完整 pipeline 的最终关系抽取能力**，不是在同一组 gold 实体上的纯关系分类能力。

- 每个系统使用自己的 NER 阶段，例如：
  - `PURE-NER -> PURE-RE`
  - `SBCHA Global+NMS -> RE-HOC`
- 关系模型训练阶段使用训练集 gold 实体。
- dev/test 阶段必须使用本系统 NER 的预测实体，禁止使用 dev/test gold 实体。
- 表中应写明完整 pipeline 名称，不能只写关系分类器名称。

如果另做“固定同一 NER 输入”的实验，应单独放在关系模块消融表，不能与完整 pipeline 主表混合。

## 2. 固定数据口径

| Split | Documents |
|---|---:|
| Train | 699 |
| Dev | 349 |
| Test | 116 |

测试集固定统计：

- gold entities：834
- gold relations：530
- entity types：7 类
- relation types：`导致`、`保护`、`达到`、`对应`、`输入`
- 当前任务只评价句内关系，不加入跨句关系。

实体的 `start` 和 `end` 均为原始样本中的字符/词元下标，且 `end` 为闭区间。所有预测必须能还原到原始 `doc_key`、句子编号和边界。

## 3. Ent：实体严格匹配

实体评价键为：

```text
(doc_key, sentence_id, start, end, entity_type)
```

只有边界和实体类型全部正确才计为 TP。嵌套实体全部保留，不得在评估前投影为扁平实体。

## 4. Rel：关系边界评价

Rel 评价键为：

```text
(doc_key, sentence_id,
 head_start, head_end,
 tail_start, tail_end,
 relation_type)
```

判定要求：

- 两端实体边界正确；
- 关系方向正确；
- 关系类型正确；
- 不检查两端实体类型。

因此，PURE 日志中的 end-to-end `f1` 若只比较关系标签和两端边界，应记为 **Rel**，不能记为 Rel+。

## 5. Rel+：关系严格评价

Rel+ 评价键为：

```text
(doc_key, sentence_id,
 head_start, head_end, head_entity_type,
 tail_start, tail_end, tail_entity_type,
 relation_type)
```

Rel+ 要求两端边界、两端实体类型、关系方向和关系类型全部正确。

预测文件最好显式导出 `head_entity_type` 和 `tail_entity_type`。对于仅包含五元关系组
`[hs, he, ts, te, relation]` 的旧格式，可从同一条样本的 `predicted_ner` 恢复端点类型：

1. 唯一端点类型直接使用；
2. 存在唯一合法类型组合时使用该组合；
3. 没有合法类型组合时，该关系必须作为 FP，不能丢弃或让评估器报错退出；
4. 多个类型组合仍无法消歧时，结果标记为 ambiguous，并要求模型重新导出显式端点类型后才能进入主表。

领域约束只允许用于确定模型预测或处理旧格式歧义，不能删除非法预测。所有非法预测均计入 FP。

## 6. Micro P/R/F1 计算

对每个样本的 gold 和 prediction 先转为集合并去重，再在整个测试集上累计：

```text
TP = |Gold ∩ Prediction|
FP = |Prediction - Gold|
FN = |Gold - Prediction|

Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

主表报告 micro Precision、Recall、F1，同时保存 TP、FP、FN。还应输出每类关系指标，但 macro-F1 不替代主表 micro-F1。

## 7. 禁止混入主表的指标

以下指标不能冒充最终 pipeline Rel/Rel+：

- `task_f1`：只在预测实体能够覆盖的候选关系上计算；
- 使用 gold dev/test 实体得到的 relation F1；
- 只检查关系标签、不检查实体边界的分类准确率；
- 按候选实体对计算的 accuracy；
- 在 test 上选择 epoch、阈值或超参数后得到的最好结果。

最终 pipeline Recall 的分母必须是完整 test gold relations，即 530，而不是“可被预测实体覆盖的 gold relations”。

## 8. Checkpoint 与多随机种子协议

- 每个 epoch 只在 dev 上评价并选择 checkpoint；
- test 只使用选定的最佳 dev checkpoint 评价；
- 主结果运行 Seed 42、43、44、45、46；
- 最终报告五个种子的均值和样本标准差；
- 单个 Seed 42 结果只能标为 preliminary，不能代替五种子主结果。

不同模型可以使用论文或官方实现规定的架构专属学习率、候选生成和损失函数，但必须记录实际配置。相同的基础条件应尽量保持一致，例如数据划分、`bert-base-chinese`、最大长度 256 和完整 test gold。

## 9. 推荐预测文件格式

每行一个 JSON 文档，至少包含：

```json
{
  "doc_key": "hazop-xxx",
  "sentences": [["...token..."]],
  "ner": [[[0, 2, "CAU"]]],
  "relations": [[[0, 2, 5, 8, "导致"]]],
  "predicted_ner": [[[0, 2, "CAU"]]],
  "predicted_relations": [[[0, 2, 5, 8, "导致"]]]
}
```

推荐另行显式保存带端点类型的关系，以避免 Rel+ 歧义。

每个模型最终至少提交：

- `resolved_config.json`
- `dev_predictions.jsonl`
- `test_predictions.jsonl`
- `test_metrics_ent.json`
- `test_metrics_rel.json`
- `test_metrics_rel_plus.json`
- `per_relation_metrics.json`
- `runtime_stats.json`

## 10. Seed 42 对齐校验值

以下数值用于检查评价程序是否与 RE-HOC 主表口径一致。

| Pipeline | Ent P/R/F1 | Rel P/R/F1 | Rel+ P/R/F1 |
|---|---:|---:|---:|
| PURE-NER -> PURE-RE | 89.98 / 90.41 / **90.19** | 86.84 / 89.62 / **88.21** | 84.83 / 87.55 / **86.17** |
| SBCHA Global+NMS -> RE-HOC | 92.22 / 92.33 / **92.27** | 88.93 / 90.94 / **89.93** | 87.45 / 89.43 / **88.43** |

对应计数：

| Pipeline / Metric | TP | FP | FN | Gold denominator |
|---|---:|---:|---:|---:|
| PURE Ent | 754 | 84 | 80 | 834 |
| PURE Rel | 475 | 72 | 55 | 530 |
| PURE Rel+ | 464 | 83 | 66 | 530 |
| RE-HOC Ent | 770 | 65 | 64 | 834 |
| RE-HOC Rel | 482 | 60 | 48 | 530 |
| RE-HOC Rel+ | 474 | 68 | 56 | 530 |

PURE Seed 42 的 Rel+ 重评中有 3 个非法端点类型组合，均按 FP 保留，没有从预测中删除。

RE-HOC 五种子主结果参考：

| Metric | Mean ± sample SD |
|---|---:|
| Ent F1 | 91.87 ± 0.41 |
| Rel F1 | 89.77 ± 0.46 |
| Rel+ F1 | 88.23 ± 0.43 |

## 11. 结果进入主表前的检查清单

- [ ] 使用自己的预测 NER，而不是 dev/test gold NER；
- [ ] test 文档数为 116；
- [ ] Ent gold denominator 为 834；
- [ ] Rel 和 Rel+ gold denominator 均为 530；
- [ ] 边界、方向和关系类型均严格匹配；
- [ ] Rel+ 额外检查两端实体类型；
- [ ] 嵌套实体和重叠关系未被删除；
- [ ] 非法预测计入 FP；
- [ ] 预测集合已去重；
- [ ] checkpoint 只由 dev 指标选择；
- [ ] 完成 Seed 42--46，并报告 mean ± sample SD；
- [ ] 保存预测文件、配置、TP/FP/FN 和每类关系指标。

若任一项不满足，该结果应标记为 `not aligned`，不得直接与 RE-HOC 主结果比较。
