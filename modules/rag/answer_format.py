from dataclasses import dataclass

from typing import Literal

from pydantic import BaseModel, Field

def source_label(source):
    parts = ["MinerU 解析，尚未与 Word 原文核对"] if source.get("source_kind") == "mineru_unverified" else []
    for field, label in (("source_file", "文件"), ("page_1_based", "解析页"),
                         ("block_1_based", "解析块"), ("parsed_row_1_based", "解析表行"), ("table_1_based", "表"), ("row_1_based", "行"),
                         ("paragraph_1_based", "段落"), ("doc_key", "记录"), ("sentence_id", "句子编号"),
                         ("edge_ids", "关系编号"), ("source_refs", "图谱引用"),
                         ("review_id", "审核编号"), ("version", "版本"), ("jsonl_record_1_based", "数据集记录位置"),
                         ("offset", "文件字符位置"), ("verification_status", "核验状态")):
        if field in source:
            value = source[field]
            parts.append(f"{label} {'、'.join(value) if isinstance(value, list) else value}")
    return "，".join(parts)

@dataclass
class Finding:
    conclusion: str
    citations: list[int]

class Highlight(BaseModel):
    citation: int
    quote: str = Field(min_length=1, max_length=510)

class EvidenceGroup(BaseModel):
    model_config = {"extra": "forbid"}
    assessment: Literal["answer", "compare", "insufficient"]
    citations: list[int] = Field(min_length=1, max_length=20)
    highlights: list[Highlight] = Field(default_factory=list, max_length=10)

def render(findings, sources):
    evidence, references, lines = [], [], []
    for n, item in enumerate(findings, 1):
        cited = [sources[i - 1] for i in dict.fromkeys(item.citations)]
        for source in cited:
            if source not in evidence:
                evidence.append(source)
        refs = " ".join(f"[{evidence.index(source) + 1}]" for source in cited)
        lines.append(f"{n}. {item.conclusion} {refs}")
        references.append(cited)
    return lines, evidence, references
