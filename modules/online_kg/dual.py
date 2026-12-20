"""Combine session graph and document evidence."""
from .phase3.answer import SYSTEM, field, synthesize

INSTRUCTIONS = SYSTEM + """
Documents 中的编号是独立检索到的报告或规程原文，也可单独作为引用。
结合两路证据回答。文档结论须由所引原文直接支持，每行独立引用；不得将不同来源拼接成因果链。
保留尚待核对的解析状态和工况。"""


def combine(question, context, refs, hits, errors):
    kg_count = len(refs)
    for ref in refs.values():
        ref["channel"] = "graph"
    lines = []
    for hit in hits:
        rid = f"R{len(refs)+1}"
        source = hit["source"]
        lines.append(f"- {rid} | {field(source['source_file'])} | {field(source.get('source_kind',''))} | {field(hit['text'])}")
        refs[rid] = dict(channel="document", source=source, excerpt=hit["text"], fact=hit["text"])
    if len(errors) == 2:
        raise RuntimeError("两路检索服务均不可用")
    result = synthesize(question, context + "\n\n## Documents\n" + "\n".join(lines), refs, system=INSTRUCTIONS)
    return dict(answer=result["answer"], status=result["status"],
                evidence=[dict(**ref["source"], citation=rid, channel=ref["channel"], excerpt=ref["excerpt"])
                          for rid, ref in result["references"].items()],
                retrieval=dict(graph=kg_count, documents=len(hits), errors=errors))
