"""One scoped LangGraph run per question. Only validated document IDs enter tools."""

import json
import re
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from modules.online_kg import dual
from modules.online_kg.phase1.extract import extract
from modules.rag.documents import stable_id
from modules.session_kg.query import retrieval
from modules.session_kg.storage import batch_path

from .intent import CONDITIONS, EQUIPMENT, classify


class State(TypedDict, total=False):
    knowledge_base_id: str
    document_ids: list[str]
    session_id: str
    question: str
    query: str
    plan: dict
    previous: dict
    graph: dict
    documents: list
    result: dict


def extract_text(text: str):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "输入.txt"
        path.write_text(text)
        return extract([path], Path(directory))


def cite(source, channel, excerpt, citation):
    return dict(
        source,
        channel=channel,
        excerpt=excerpt,
        citation=citation,
        evidence_id=stable_id(source["document_id"], source["chunk_id"], channel, source.get("relation_id")),
    )


def matches_scope(plan, source, text):
    conditions = {c for c in CONDITIONS if c in text}
    if plan["condition"] and conditions and plan["condition"] not in conditions:
        return False
    equipment = plan["entity"]
    if plan["entity_type"] == "EQUN":
        tags = re.findall(r"[a-zA-Z]{1,6}-?\d+[a-zA-Z]?", text)
        if (
            tags
            and equipment
            and equipment.upper().replace("-", "") not in {t.upper().replace("-", "") for t in tags}
        ):
            return False
    if equipment and equipment not in text:
        others = EQUIPMENT.findall(text)
        if others and any(other.endswith(equipment[-2:]) for other in others):
            return False
    if plan.get("unit"):
        units = re.findall(r"[一-龥A-Za-z0-9-]{2,20}装置", text)
        if units and plan["unit"] not in text:
            return False
    unit = source.get("process_unit")
    return not (unit and plan.get("unit") and unit != plan["unit"])


def run(question, kb, docs, history, saver, thread, progress):
    events = []
    errors = []
    linked = None
    lock = Lock()
    stack = ExitStack()
    functions = None

    def loaders(query):
        nonlocal functions
        with lock:
            if functions is None:
                functions = stack.enter_context(retrieval(query, kb, docs))
            return functions

    def invoke(fn, **args):
        start = time.monotonic()
        event = dict(name=fn.name, args=args, count=0, evidence_ids=[], status="ok")
        progress(fn.name)
        try:
            value = fn.invoke(args)
            event["count"] = len(value)
            event["evidence_ids"] = [r["evidence_id"] for r in value if "evidence_id" in r]
            return value
        except Exception as exc:
            event.update(status="error", error=type(exc).__name__)
            if fn.name in ("kg_search_tool", "entity_linking_tool", "rag_search_tool"):
                raise
            return []
        finally:
            event["ms"] = round((time.monotonic() - start) * 1000, 1)
            events.append(event)

    @tool
    def entity_linking_tool(query: str):
        """按名称、别名或位号定位图谱起点。"""
        nonlocal linked
        linked = loaders(query)[0](query)
        return linked[2]

    @tool
    def kg_search_tool(query: str, relation: str | None, direction: str | None):
        """沿允许的有向关系扩展并返回原文依据。"""
        _, refs = loaders(query)[1](linked, relation, direction)
        for ref in refs.values():
            source = ref["source"]
            source["relation_id"] = stable_id(ref["head_id"], ref["relation"], ref["tail_id"])
            source["entity_ids"] = [ref["head_id"], ref["tail_id"]]
            ref["evidence_id"] = cite(source, "graph", ref["excerpt"], "")["evidence_id"]
        return list(refs.values())

    @tool
    def rag_search_tool(query: str):
        """召回文档原文并融合关键词及向量排名。"""
        hits = loaders(query)[2](query)
        for hit in hits:
            hit["evidence_id"] = cite(hit["source"], "document", hit["text"], "")["evidence_id"]
        return hits

    @tool
    def extraction_tool(text: str):
        """仅抽取本轮提供的文字。"""
        return extract_text(text)

    @tool
    def evidence_lookup_tool(turn: int, ordinal: int):
        """按历史轮次和结论序号回查原始片段。"""
        if not 1 <= turn <= len(history):
            return []
        prior = history[turn - 1]
        lines = [line for line in prior["answer"].splitlines() if re.search(r"\[R\d+\]", line)]
        if not 1 <= ordinal <= len(lines):
            return []
        ids = re.findall(r"\[(R\d+)\]", lines[ordinal - 1])
        found = []
        for item in prior["evidence"]:
            if item["citation"] not in ids or item["document_id"] not in docs:
                continue
            path = batch_path(kb, item["document_id"]) / "records.json"
            chunk = json.loads(path.read_text())["chunks"].get(item["chunk_id"])
            if chunk and chunk["text"] == item["excerpt"]:
                found.append(item)
        return found

    candidates = {}

    @tool
    def condition_check_tool(evidence_ids: list[str], plan: dict):
        """按设备和工况核对当前范围内的证据。"""
        return [
            candidates[key]
            for key in evidence_ids
            if matches_scope(plan, candidates[key]["source"], candidates[key]["excerpt"])
        ]

    def route(state):
        plan, method = classify(question, state.get("previous", {}))
        if plan.use_history:
            previous = state.get("previous", {})
            for field in ("entity", "entity_type", "condition", "unit", "state"):
                if not getattr(plan, field) and previous.get(field):
                    setattr(plan, field, previous[field])
        info = plan.model_dump()
        info["method"] = method
        prefix = [s for s in (plan.unit, plan.entity, plan.state, plan.condition) if s and s not in question]
        query = " ".join([*prefix, question])
        if plan.use_history and plan.target != "general" and not re.search("措施|后果|原因", question):
            query += " " + {"safeguard": "保护措施", "cause": "原因", "effect": "后果"}[plan.target]
        if plan.intent == "search" and plan.use_history and not prefix and not plan.entity:
            query = state.get("previous", {}).get("query", query)
        if plan.intent in ("knowledge_qa", "search") and not docs:
            info.update(intent="clarify", need_clarification=True)
        progress("route")
        return {"plan": info, "query": query, "graph": {}, "documents": [], "result": {}}

    def graph(state):
        plan = state["plan"]
        try:
            seeds = invoke(entity_linking_tool, query=state["query"])
            if not seeds:
                return {"graph": {}}
            tags = {s["name"] for s in seeds if s["kind"] == "EQUN"}
            if len(tags) > 1 and not plan["entity"]:
                return {"graph": {"ambiguous": True}}
            refs = invoke(
                kg_search_tool, query=state["query"], relation=plan["relation"], direction=plan["direction"]
            )
            return {"graph": {"refs": refs}}
        except Exception:
            errors.append("图谱")
            return {"graph": {}}

    def documents(state):
        try:
            return {"documents": invoke(rag_search_tool, query=state["query"])}
        except Exception:
            errors.append("文档")
            return {"documents": []}

    def merge(state):
        if state["graph"].get("ambiguous"):
            return {"result": {"answer": "匹配到多个设备，请补充设备位号。"}}
        refs = state["graph"].get("refs", [])
        for ref in refs:
            candidates[ref["evidence_id"]] = ref
        for hit in state["documents"]:
            candidates[hit["evidence_id"]] = dict(hit, excerpt=hit["text"])
        accepted = invoke(condition_check_tool, evidence_ids=list(candidates), plan=state["plan"])
        if any(e["name"] == "condition_check_tool" and e["status"] == "error" for e in events):
            return {"result": {"answer": "工况核对失败，无法确认依据，请重试。", "status": "error"}}
        if state["plan"]["intent"] == "search" and errors:
            return {"result": {"answer": "文档检索失败，请检查索引和模型配置。", "status": "error"}}
        hits = [item for item in accepted if "fact" not in item]
        selected = [item for item in accepted if "fact" in item]
        if state["plan"]["intent"] == "search":
            evidence = [cite(h["source"], "document", h["text"], f"R{i}") for i, h in enumerate(hits, 1)]
            answer = "\n\n".join(f"{e['excerpt']} [{e['citation']}]" for e in evidence)
            return {"result": {"answer": answer or "未找到符合范围的原文。", "evidence": evidence}}
        if len(errors) == 2:
            return {"result": {"answer": "两路检索均失败，请检查索引和模型配置。", "status": "error"}}
        numbered = {f"R{i}": item for i, item in enumerate(selected, 1)}
        context = "\n".join(
            f"{rid} | {r['fact']} | {dual.field(r['excerpt'])}" for rid, r in numbered.items()
        )
        progress("synthesizing")
        result = dual.combine(state["query"], context, numbered, hits, errors)
        progress("checking_answer")
        result["evidence"] = [cite(e, e["channel"], e["excerpt"], e["citation"]) for e in result["evidence"]]
        return {"result": result}

    def direct(state):
        plan = state["plan"]
        if plan["intent"] == "trace":
            turn = plan["turn"] or len(history)
            found = invoke(evidence_lookup_tool, turn=turn, ordinal=plan["ordinal"])
            answer = "\n\n".join(f"{e['excerpt']} [{e['citation']}]" for e in found)
            return {
                "result": {"answer": answer or "该轮结论不存在，或证据已超出当前范围。", "evidence": found}
            }
        if plan["intent"] == "extract":
            text = re.split(r"[:：\n]", question, maxsplit=1)
            if len(text) < 2 or not text[1].strip():
                return {"result": {"answer": "请在“提取实体和关系：”后附上原文。"}}
            rows = invoke(extraction_tool, text=text[1].strip())
            lines = []
            for row in rows:
                names = [e[1] for e in row["entities"]]
                lines.extend(f"- {e[1]}（{e[0]}）" for e in row["entities"])
                lines.extend(f"- {names[h]} → {label} → {names[t]}" for h, label, t in row["triples"])
            return {"result": {"answer": "\n".join(lines) or "未识别到实体或关系。"}}
        return {
            "result": {
                "answer": "请补充设备名称、位号或所指的异常状态。" if docs else "请选择已完成本地索引的文档。"
            }
        }

    def save(state):
        plan = state["plan"]
        result = dict(state["result"])
        result.setdefault("evidence", [])
        result.setdefault("retrieval", dict(graph=0, documents=len(state["documents"]), errors=errors))
        failed = [e for e in events if e["status"] == "error"]
        if failed and plan["intent"] in ("extract", "trace"):
            result.update(answer="工具执行失败，请检查模型或来源后重试。", status="error")
        result.update(plan=plan, query=state["query"], tools=events)
        previous = state.get("previous", {})
        if plan["intent"] in ("knowledge_qa", "search") and not state["graph"].get("ambiguous"):
            previous = dict(plan, query=state["query"])
        return {"previous": previous, "result": result}

    def dispatch(state):
        return {"knowledge_qa": ["graph_search", "documents_search"], "search": "documents_search"}.get(
            state["plan"]["intent"], "direct"
        )

    flow = StateGraph(State)
    for name, fn in [
        ("route", route),
        ("graph_search", graph),
        ("documents_search", documents),
        ("merge", merge),
        ("direct", direct),
        ("save", save),
    ]:
        flow.add_node(name, fn)
    flow.add_edge(START, "route")
    flow.add_conditional_edges("route", dispatch)
    flow.add_edge("graph_search", "merge")
    flow.add_edge("documents_search", "merge")
    flow.add_edge("merge", "save")
    flow.add_edge("direct", "save")
    flow.add_edge("save", END)
    with stack:
        app = flow.compile(checkpointer=saver)
        return app.invoke(
            {"question": question, "knowledge_base_id": kb, "document_ids": docs, "session_id": thread},
            {"configurable": {"thread_id": thread}},
        )["result"]
