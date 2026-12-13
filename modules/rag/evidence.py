"""Source-constrained graph evidence alignment. Raw excerpts stay in the local process."""
import re
from dataclasses import dataclass

from .documents import RagError, TAG_PATTERN, sha
from .retriever import matches_scope_terms

SOURCE = re.compile(r"([^\s|;]{1,128})\|(\d{1,6})\|(\d{1,8})-(\d{1,8})\|(\d{1,8})-(\d{1,8})")
QUALIFIER = re.compile(
    r"可能|或许|假设|假定|如果|除非|仅|只有|当.{0,80}时|^(?:若|如|当)|"
    r"条件下|工况下|(?:试验|测试|演练|模拟|假想)(?:期间|场景|情景|条件|工况)"
)
NEGATION = re.compile(r"否[：:]|并非|不会|未能|无法|禁止|无关|不适用|(?:不|未|不能)(?:导致|造成|引起|致使|防止|避免|防范)")
BREAKS = re.compile(r"[^。；;！？!?\n]+")
SCOPE_COLUMN = re.compile(r"适用|条件|工况|限制|试验|测试|演练|模拟|假想|场景|情景|前提|上下文|备注|说明")
CAUSAL_LINK = r"[，,:：]?(?:导致|造成|引起|致使)[，,:：]?"
COLUMNS = {
    "导致": ({"原因"}, {"后果"}),
    "保护": ({"保护措施", "现有保护措施", "现有控制措施"}, {"危险状态", "偏差", "详细偏差"}),
}


@dataclass(frozen=True)
class Fact:
    head: str
    relation: str
    tail: str


def valid_names(*names):
    return all(isinstance(name, str) and 0 < len(name.strip()) <= 256 for name in names)


def comparison_text(value):
    return re.sub(r"[ \t]+", " ", value.strip())


def parse_refs(value):
    if not isinstance(value, str) or len(value) > 32_768:
        return {}
    refs = {}
    for raw in value.split(";"):
        match = SOURCE.fullmatch(raw)
        if not match:
            return {}
        sentence, start, end, tail_start, tail_end = map(int, match.groups()[1:])
        if start > end or tail_start > tail_end:
            return {}
        refs.setdefault((match[1], sentence), []).append(raw)
    return refs


def graph_facts(row, kind):
    if kind == "safeguards":
        head, tail = row.get("action"), row.get("protected_state")
        if valid_names(head, tail):
            return [Fact(head, "保护", tail)], [parse_refs(row.get("source_refs"))]
        return [], []
    provenance = row.get("edge_provenance")
    record, sentence = row.get("doc_key"), row.get("sentence_id")
    nodes = row.get("nodes") if kind == "hazard" else [row.get("action"), row.get("protected_state")]
    relations = row.get("relations") if kind == "hazard" else ["保护"]
    ids = row.get("edge_ids")
    if (not isinstance(nodes, list) or not 2 <= len(nodes) <= 5 or not valid_names(*nodes)
            or relations != ["导致" if kind == "hazard" else "保护"] * (len(nodes) - 1)
            or not isinstance(ids, list) or len(ids) != len(relations) or not valid_names(*ids)):
        return [], []
    facts = [Fact(head, relation, tail) for head, relation, tail in zip(nodes, relations, nodes[1:])]
    sources = []
    for i in range(len(facts)):
        edge = provenance[i] if isinstance(provenance, list) and len(provenance) == len(facts) else None
        if (not isinstance(edge, dict) or not isinstance(record, str) or not record
                or type(sentence) is not int or sentence < 0 or type(edge.get("sentence_id")) is not int):
            sources.append({})
            continue
        # Native mention edges have a single record and sentence. Derive the existing
        # canonical source-ref encoding from the persisted mention coordinates.
        spans = [edge.get(key) for key in ("head_start", "head_end", "tail_start", "tail_end")]
        if (edge.get("doc_key") != record or edge["sentence_id"] != sentence
                or edge.get("mentions_match") is not True
                or any(type(x) is not int or x < 0 for x in spans)):
            sources.append({})
            continue
        sources.append(parse_refs(f"{record}|{sentence}|{spans[0]}-{spans[1]}|{spans[2]}-{spans[3]}"))
    return facts, sources


def reconstruct(chunks):
    """Return complete text and cell boundaries, validating all overlaps."""
    text = ""
    cells = {}
    for chunk in sorted(chunks, key=lambda c: c.metadata["start"]):
        start, end = chunk.metadata["start"], chunk.metadata["end"]
        overlap = min(len(text) - start, len(chunk.text))
        if overlap < 0 or end - start != len(chunk.text) or text[start:start + overlap] != chunk.text[:overlap]:
            raise RagError("index_corrupt", "来源片段范围不一致。")
        text += chunk.text[overlap:]
        for span in chunk.metadata.get("cell_spans", ()):
            cell = span["cell_1_based"]
            left, right, label = cells.get(cell, (span["start"], span["end"], span.get("column")))
            if label != span.get("column"):
                raise RagError("index_corrupt", "同一来源单元格使用了不同列名。")
            cells[cell] = min(left, span["start"]), max(right, span["end"]), label
    if any(chunk.metadata["content_hash"] != sha(text) for chunk in chunks):
        raise RagError("index_corrupt", "来源片段与记录哈希不一致。")
    return text, list(cells.values()) or [(0, len(text), None)]


def clause_status(clause, fact):
    head, tail = (re.escape(comparison_text(value)) for value in (fact.head, fact.tail))
    if not head or not tail or head == tail:
        return None
    sentence = comparison_text(clause)
    separator = "[，,:：]?"
    if fact.relation == "导致":
        # Require a whole explicit clause. In particular, co-occurrence in adjacent
        # cells, reverse direction and qualifiers cannot validate a graph edge.
        pattern = rf"(?:由于|因为)?{head}{separator}(?:直接)?(?:导致|造成|引起|致使){separator}{tail}"
        opposite = rf"(?:由于|因为)?{tail}{separator}(?:直接)?(?:导致|造成|引起|致使){separator}{head}"
        negative = rf"{head}{separator}(?:并不|不会|不|未|未能)(?:导致|造成|引起|致使){separator}{tail}"
    else:
        pattern = (rf"(?:{head}{separator}(?:可以|可|能够|用于)?(?:防止|避免|防范){separator}{tail}"
                   rf"|为(?:防止|避免|防范){tail}{separator}(?:设置|采用|安装|启用){head})")
        opposite = r"(?!)"
        negative = rf"{head}{separator}(?:无法|不能|不可|未能)(?:防止|避免|防范){separator}{tail}"
    if re.fullmatch(negative, sentence) or re.fullmatch(opposite, sentence):
        return "CONFLICTING"
    if re.fullmatch(pattern, sentence) and not QUALIFIER.search(sentence):
        return "SUPPORTED"
    return None


def has_scope(chunks, passages, text):
    section = chunks[0].metadata.get("section") or ""
    return bool(QUALIFIER.search(text) or QUALIFIER.search(section) or NEGATION.search(text)
                or any(label and SCOPE_COLUMN.search(label) and text[left:right].strip()
                       for left, right, label in passages))


def citation(chunks, text, start, end, raw_refs, status, basis):
    chunk = next((c for c in chunks if c.metadata["start"] <= start and c.metadata["end"] >= end), None)
    if chunk is not None:
        return {**chunk.source(), "graph_source_refs": raw_refs, "text": text[start:end],
                "excerpt_start": start, "excerpt_end": end, "verification_status": status,
                "evidence_basis": basis}


def check_fact(fact, chunks, passages, text, raw_refs, scoped):
    matches = []

    def add(status, start, end, basis):
        excerpt = citation(chunks, text, start, end, raw_refs, status, basis)
        if excerpt is not None:
            matches.append((status, excerpt))

    for left, right, _ in passages:
        clauses = [clause for clause in BREAKS.finditer(text, left, right) if clause.group().strip()]
        for clause in clauses:
            status = clause_status(clause.group(), fact)
            if status is None or (status == "SUPPORTED" and (scoped or len(clauses) != 1)):
                continue
            add(status, clause.start(), clause.end(), "explicit_clause")
    if not matches and not scoped:
        head_roles, tail_roles = COLUMNS[fact.relation]
        heads = [(a, b) for a, b, label in passages if label in head_roles]
        tails = [(a, b) for a, b, label in passages if label in tail_roles]
        if len(heads) == len(tails) == 1:
            (h_start, h_end), (t_start, t_end) = heads[0], tails[0]
            if (comparison_text(text[h_start:h_end]) == comparison_text(fact.head)
                    and comparison_text(text[t_start:t_end]) == comparison_text(fact.tail)):
                add("SUPPORTED", min(h_start, t_start), max(h_end, t_end), "explicit_columns")
    if not matches:
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "relation_not_supported", "evidence": []}
    conflicts = [item for status, item in matches if status == "CONFLICTING"]
    if conflicts:
        return {"status": "CONFLICTING", "reason": "negative_or_reverse_relation", "evidence": conflicts[:1]}
    return {"status": "SUPPORTED", "reason": None, "evidence": [matches[0][1]]}


def check_path(facts, chunks, passages, text, refs):
    """A path needs a contiguous statement connecting its intermediate mentions."""
    names = [facts[0].head, *(fact.tail for fact in facts)]
    pattern = CAUSAL_LINK.join(re.escape(comparison_text(name)) for name in names)
    for left, right, _ in passages:
        clauses = [clause for clause in BREAKS.finditer(text, left, right) if clause.group().strip()]
        if len(clauses) != 1 or not re.fullmatch(pattern, comparison_text(clauses[0].group())):
            continue
        clause = clauses[0]
        evidence = [citation(chunks, text, clause.start(), clause.end(), raw, "SUPPORTED", "explicit_path")
                    for raw in refs]
        if all(evidence):
            return [{"status": "SUPPORTED", "reason": None, "evidence": [item]} for item in evidence]
    return None


def aligned_span(raw_ref, anchor, fact):
    match = SOURCE.fullmatch(raw_ref)
    _, head_start, head_end, tail_start, tail_end = map(int, match.groups()[1:])
    base, tokens = anchor
    h_start, h_end, t_start, t_end = (value - base for value in (head_start, head_end, tail_start, tail_end))
    if not (0 <= h_start <= h_end < len(tokens) and 0 <= t_start <= t_end < len(tokens)):
        return False
    return (comparison_text("".join(tokens[h_start:h_end + 1])) == comparison_text(fact.head)
            and comparison_text("".join(tokens[t_start:t_end + 1])) == comparison_text(fact.tail))


def align_row(row, kind, rag, *, source_ref=None, document_id=None, equipment=None, scope_terms=()):
    facts, all_sources = graph_facts(row, kind)
    common = set.intersection(*(set(refs) for refs in all_sources)) if all_sources else set()
    result = {"facts": [fact.__dict__ for fact in facts], "common_sources": sorted({ref for ref, _ in common}),
              "source_evaluations": []}
    selected = [(ref, sentence) for ref, sentence in sorted(common) if source_ref is None or ref == source_ref]
    if not selected:
        reason = ("specified_source_not_common" if source_ref and common else
                  "no_common_source" if len(facts) > 1 else "graph_source_missing")
        return {**result, "verification_status": "SOURCE_MISMATCH", "reason": reason}
    if kind == "hazard" and len(facts) > 1:
        edges = row["edge_provenance"]
        if any((left["tail_start"], left["tail_end"]) != (right["head_start"], right["head_end"])
               for left, right in zip(edges, edges[1:])):
            return {**result, "verification_status": "SOURCE_MISMATCH", "reason": "adjacent_mention_mismatch"}

    evaluations = result["source_evaluations"]
    required_tags = {value.upper() for value in ((equipment,) if isinstance(equipment, str) else equipment or ())}
    graph_tags = {match.group().upper() for fact in facts for endpoint in (fact.head, fact.tail)
                  for match in TAG_PATTERN.finditer(endpoint)}
    for ref, sentence in selected[:20]:
        try:
            chunks = rag.locate(ref, document_id)
        except RagError as exc:
            if exc.code != "ambiguous_source":
                raise
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "status": "SOURCE_MISMATCH",
                                "reason": "ambiguous_source", "edges": []})
            continue
        if not chunks:
            mismatch = bool(document_id and rag.by_source.get(ref))
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "edges": [],
                                "status": "SOURCE_MISMATCH" if mismatch else "NOT_VERIFIED",
                                "reason": "document_mismatch" if mismatch else "source_mapping_missing"})
            continue
        if any(chunk.metadata["source_sentences"].get(ref) != sentence for chunk in chunks):
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "edges": [],
                                "status": "SOURCE_MISMATCH", "reason": "sentence_mismatch"})
            continue
        if not required_tags.issubset(graph_tags) or not required_tags.issubset(chunks[0].metadata["equipment"]):
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "edges": [],
                                "status": "SOURCE_MISMATCH", "reason": "rag_no_results"})
            continue
        if scope_terms and not any(matches_scope_terms(chunk, scope_terms) for chunk in chunks):
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "edges": [],
                                "status": "SOURCE_MISMATCH", "reason": "scope_mismatch"})
            continue
        originals = [{"text": chunk.text, "source": chunk.source(),
                      "whole_record": sha(chunk.text) == chunk.metadata["content_hash"]} for chunk in chunks]
        anchor = chunks[0].metadata["source_anchors"].get(ref)
        if not anchor:
            evaluations.append({"source_ref": ref, "sentence_id": sentence, "edges": [],
                                "status": "NOT_VERIFIED", "reason": "mention_anchor_missing", "originals": originals})
            continue
        if any(chunk.metadata["source_anchors"].get(ref) != anchor for chunk in chunks):
            raise RagError("index_corrupt", "同一来源的图谱坐标基准不一致。")
        text, passages = reconstruct(chunks)
        scoped = has_scope(chunks, passages, text)
        matching = [[raw for raw in refs[(ref, sentence)] if aligned_span(raw, anchor, fact)]
                    for fact, refs in zip(facts, all_sources)]
        edges = [
            check_fact(fact, chunks, passages, text, refs, scoped) if refs else
            {"status": "SOURCE_MISMATCH", "reason": "mention_span_mismatch", "evidence": []}
            for fact, refs in zip(facts, matching)
        ]
        statuses = {edge["status"] for edge in edges}
        path_edges = None
        if len(facts) > 1 and all(matching) and not scoped and "CONFLICTING" not in statuses:
            path_edges = check_path(facts, chunks, passages, text, matching)
            if path_edges:
                edges, statuses = path_edges, {"SUPPORTED"}
        if "CONFLICTING" in statuses:
            status = "CONFLICTING"
        elif statuses == {"SUPPORTED"} and (len(facts) == 1 or path_edges):
            status = "SUPPORTED"
        elif "SUPPORTED" in statuses:
            status = "PARTIALLY_SUPPORTED"
        elif "SOURCE_MISMATCH" in statuses:
            status = "SOURCE_MISMATCH"
        else:
            status = "INSUFFICIENT_EVIDENCE"
        reason = ("mention_span_mismatch" if "SOURCE_MISMATCH" in statuses
                  else None if status == "SUPPORTED"
                  else "path_context_missing" if statuses == {"SUPPORTED"}
                  else "relation_not_supported")
        evaluations.append({"source_ref": ref, "sentence_id": sentence, "status": status, "edges": edges,
                            "reason": reason, "originals": originals})
    statuses = {item["status"] for item in evaluations}
    if "SUPPORTED" in statuses and "CONFLICTING" in statuses:
        status = "PARTIALLY_SUPPORTED"
    else:
        status = next(state for state in ("SUPPORTED", "CONFLICTING", "PARTIALLY_SUPPORTED",
                                          "INSUFFICIENT_EVIDENCE", "SOURCE_MISMATCH", "NOT_VERIFIED") if state in statuses)
    reason = None if status == "SUPPORTED" else next(
        (entry["reason"] for entry in evaluations if entry["status"] == status),
        "conflicting_sources",
    )
    return {**result, "verification_status": status, "reason": reason, "sources_truncated": len(selected) > 20}


def verify_rows(rows, kind, rag, **constraints):
    aligned = [align_row(row, kind, rag, **constraints) for row in rows]
    evidence = [item for row in aligned for source in row["source_evaluations"]
                for edge in source["edges"] for item in edge["evidence"]]
    if not aligned:
        status = "empty"
    elif all(row["verification_status"] == "SUPPORTED" for row in aligned):
        status = "ok"
    elif evidence:
        status = "partial"
    else:
        status = "unverified"
    return {"results": aligned, "status": status}, list({(e["chunk_id"], e["excerpt_start"], tuple(e["graph_source_refs"])): e
                                                        for e in evidence}.values())
