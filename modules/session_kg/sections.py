"""Section parents over ordered, immutable evidence chunks."""

import json
import re
from types import SimpleNamespace

from modules.rag.documents import HEADING, stable_id
from modules.rag.retriever import KeywordIndex, rrf, tags, terms

TOC = re.compile(r"\bPAGEREF\b|_Toc\d+|^TOC\s+\\|[.…·]{3,}\s*\d+$|^目\s*录$", re.I)
PREFIX = re.compile(
    r"^(?:#{1,6}\s*|第[一二三四五六七八九十百0-9]+[章节篇]\s*|\d+(?:\.\d+)*(?:[、.]\s*|\s+)(?=[一-龥A-Za-z])|[一二三四五六七八九十]+、)"
)
TITLE_END = re.compile(
    r"(?:原理|概述|流程|说明|步骤|方法|措施|要求|注意事项|操作规程|目的|特点|定义|组成|范围|分析|控制|条件|简介|概况|分类)$"
)
MAX_PARENT_CHARS = 1500
MAX_CHILDREN = 12
MAX_RESULTS = 8


def heading(text, source):
    if "\n" in text or source.get("start", 0) or len(text) > 72 or re.search(r"[。！？；，,;]", text):
        return False
    return bool(
        text == source.get("section")
        or HEADING.match(text)
        or text.startswith("#")
        or (len(text) <= 28 and TITLE_END.search(text))
    )


def build_parents(chunks):
    """Group within one source and section. Table rows never supply neighbours to each other."""
    parents = []
    current = None
    previous = None
    title = ""
    size = 0
    for cid, chunk in chunks.items():
        source = json.loads(chunk["source"])
        text = chunk["text"].strip()
        path = source.get("headings") or []
        section = path[-1]["title"] if path else source.get("section") or ""
        row = any(key in source for key in ("row_1_based", "parsed_row_1_based", "cell_spans"))
        boundary = (
            source.get("document_id"),
            source.get("source_file"),
            section,
            source.get("process_unit"),
            source.get("record_key", cid) if row else None,
        )
        if boundary != previous:
            current = None
            title = section
            previous = boundary
        if not row and TOC.search(text):
            current = None
            title = ""
            continue
        # Some text loaders keep the title and the first paragraph in one record.
        if not row and "\n" in text and heading(text.splitlines()[0], source):
            current = None
            title = text.splitlines()[0]
        elif not row and heading(text, source):
            title = text
            current = None
            continue
        if current is None or size + len(text) > MAX_PARENT_CHARS or len(current["children"]) >= MAX_CHILDREN:
            current = dict(id=stable_id("parent", cid), title=title, children=[])
            parents.append(current)
            size = 0
        current["children"].append(cid)
        size += len(text)
    return parents


def normalize(text):
    return re.sub(r"[\s的？?。！!：:]", "", text.casefold())


def retrieve(query, chunks, parents, dense):
    """Fuse child recalls, rerank with title and text matches, then expand within parents."""
    ids = [cid for parent in parents for cid in parent["children"]]
    if not ids:
        return []
    positions = {cid: i for i, cid in enumerate(ids)}
    keyword = KeywordIndex([SimpleNamespace(text=chunks[c]["text"]) for c in ids])
    sparse = keyword.search(query, set(positions.values()), 30)
    ranked = sorted(
        ((positions[k], v) for k, v in dense.items() if k in positions), key=lambda item: -item[1]
    )[:30]
    fused = {ids[i]: score for i, score in rrf((sparse, ranked), 60)}
    question = normalize(query)
    topic = re.sub(r"^(?:请|帮我|介绍一下|介绍|解释一下|解释|简述|什么是|查找|查询)+", "", question)
    topic = re.sub(r"(?:是什么|有哪些|原文)$", "", topic) or question
    words = set(terms(topic))
    equipment = tags(query)
    candidates = []
    for parent in parents:
        title = normalize(PREFIX.sub("", parent["title"]))
        exact = bool(title and title == topic)
        related = len(title) >= 3 and (title in question or (len(topic) >= 3 and topic in title))
        title_score = 4 if exact else 1.5 if related else 0
        for pos, cid in enumerate(parent["children"]):
            if not title_score and cid not in fused:
                continue
            text = chunks[cid]["text"]
            overlap = len(words.intersection(terms(normalize(text)))) / max(1, len(words))
            score = title_score + 30 * fused.get(cid, 0) + overlap
            if equipment and equipment.intersection(tags(text)):
                score += 4
            candidates.append((score, exact, parent, pos))

    candidates.sort(key=lambda item: -item[0])
    selected = {}

    def add(parent, pos):
        if 0 <= pos < len(parent["children"]) and len(selected) < MAX_RESULTS:
            selected[parent["children"][pos]] = parent

    # A direct section request needs its body, including paragraphs with no shared query terms.
    if candidates and candidates[0][1] and not equipment:
        for _, exact, parent, pos in candidates:
            if exact:
                add(parent, pos)
    else:
        anchors = candidates[:5]
        for _, _, parent, pos in anchors:
            add(parent, pos)
        for _, _, parent, pos in anchors:
            add(parent, pos - 1)
            add(parent, pos + 1)

    results = []
    # Keep parent relevance order, but present its children in reading order.
    seen = set()
    for parent in selected.values():
        if parent["id"] in seen:
            continue
        seen.add(parent["id"])
        for cid in parent["children"]:
            if cid in selected:
                source = json.loads(chunks[cid]["source"])
                source["parent_id"] = parent["id"]
                if parent["title"]:
                    source["section"] = parent["title"]
                results.append(dict(source=source, text=chunks[cid]["text"]))
    return results
