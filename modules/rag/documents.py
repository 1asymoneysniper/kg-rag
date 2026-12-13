"""Local document loaders and stable, record-aware chunks."""
import csv
import hashlib
import io
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from modules.data_processing.io import parse_jsonl, read_jsonl
from modules.data_processing.word import cell_text, paragraph_text, word_body
from modules.neo4j.source import SourceResolver

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "modules/dataset"
WORD_FORMATS = {".doc", ".docx"}
COMPLEX_FORMATS = WORD_FORMATS | {".pdf", ".xls", ".xlsx"}
IMPORT_FORMATS = COMPLEX_FORMATS | {".md", ".txt", ".csv"}
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
TAG_PATTERN = re.compile(r"(?<![a-z0-9_-])[a-z]{1,8}[-_]?[0-9][a-z0-9]*(?:[-_][a-z0-9]+)*(?![a-z0-9_-])", re.I)
HEADING = re.compile(r"^(?:第[一二三四五六七八九十百0-9]+[章节篇]|附件\s*\d+|\d+(?:\.\d+){1,4}\s+\D)")
TABLE_LABELS = {"序号", "节点编号", "单元名称", "偏差", "原因", "后果", "建议措施内容", "设备位号"}


class RagError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    document_name: str
    document_type: str
    locator: dict
    text: str
    sha256: str
    record_id: str | None = None
    section: str | None = None
    process_unit: str | None = None
    cells: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    source_sentences: tuple[tuple[str, int], ...] = ()
    source_anchors: tuple = ()
    source_kind: str = "original"
    headings: tuple[tuple[int, str], ...] = ()

    @property
    def record_key(self):
        return stable_id(self.document_id, self.locator)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    record_key: str
    document_id: str
    document_name: str
    document_type: str
    record_id: str | None
    text: str
    metadata: dict

    def hit(self, method, score):
        payload = asdict(self)
        payload["metadata"].pop("source_anchors")
        return {**payload, "method": method, "score": score, "source": self.source()}

    def source(self):
        result = {key: self.metadata[key] for key in
                  ("source_file", "sha256", "start", "end", "source_kind")}
        for key in ("section", "headings", "process_unit", "cell_spans"):
            if self.metadata.get(key):
                result[key] = self.metadata[key]
        result.update(self.metadata["locator"])
        result.update(document_id=self.document_id, chunk_id=self.chunk_id, record_key=self.record_key)
        if self.record_id:
            result["doc_key"] = self.record_id
        if self.metadata["source_refs"]:
            result["source_refs"] = self.metadata["source_refs"]
        return result


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_id(*parts):
    return sha(json.dumps(parts, ensure_ascii=False, sort_keys=True))[:32]


def compact(text):
    return "".join(text.split())


def checked_file(path):
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise RagError("document_missing", f"文档不存在（{path.name}）。") from None
    except OSError:
        raise RagError("document_unreadable", "无法读取文档。") from None
    if not size:
        raise RagError("document_empty", "文档为空。")
    if size > MAX_DOCUMENT_BYTES:
        raise RagError("document_too_large", "文档超过大小限制。")


def word_records(suffix, content, info):
    if suffix == ".doc":
        # textutil is the existing macOS converter. Locator coordinates refer to its output.
        try:
            converted = subprocess.run(
                ["/usr/bin/textutil", "-convert", "docx", "-stdout", "-stdin", "-format", "doc"],
                input=content, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=45,
            ).stdout
        except FileNotFoundError:
            raise RagError("converter_unavailable", "读取旧版 DOC 需要本机 textutil。") from None
        except subprocess.TimeoutExpired:
            raise RagError("document_timeout", "旧版 DOC 转换超时。") from None
        body = word_body(io.BytesIO(converted))
        basis = "textutil_docx"
    else:
        body = word_body(io.BytesIO(content))
        basis = "wordprocessingml"

    section = None
    paragraph = table = 0
    for element in body:
        if element.tag.endswith("}p"):
            paragraph += 1
            text = paragraph_text(element)
            style = element.find("./{*}pPr/{*}pStyle")
            if text and (HEADING.match(text) or
                         style is not None and any(value.lower().startswith("heading") for value in style.attrib.values())):
                section = text[:200]
            if text:
                yield DocumentRecord(**info, text=text, section=section,
                                     locator={"basis": basis, "paragraph_1_based": paragraph})
        elif element.tag.endswith("}tbl"):
            table += 1
            columns = ()
            for number, row in enumerate(element.findall("{*}tr"), 1):
                nodes = row.findall("{*}tc")
                cells = tuple(cell_text(cell) for cell in nodes)
                if number == 1 and (TABLE_LABELS.intersection(cells) or row.find("./{*}trPr/{*}tblHeader") is not None):
                    columns = cells
                if len(columns) == len(cells) and not any(cell.find("./{*}tcPr/{*}gridSpan") is not None for cell in nodes):
                    labels = columns
                else:
                    labels = ()
                process_unit = next((value for label, value in zip(labels, cells)
                                     if number > 1 and label == "单元名称" and value), None)
                if any(cells):
                    yield DocumentRecord(**info, text=" | ".join(cells), section=section, cells=cells, columns=labels,
                                         process_unit=process_unit,
                                         locator={"basis": basis, "table_1_based": table, "row_1_based": number})


def csv_records(content, info):
    rows = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    columns = ()
    for number, cells in enumerate(rows, 1):
        if not any(cell.strip() for cell in cells):
            continue
        if not columns:
            columns = tuple(cell.strip() for cell in cells)
        values = tuple(cells)
        yield DocumentRecord(
            **info, locator={"basis": "csv", "row_1_based": number},
            cells=values, columns=columns if len(columns) == len(values) else (),
            text=" | ".join(values),
        )


def load_document(path: Path, document_id: str, document_type: str, expected_sha=None, *, word_loader=word_records, complex_loader=None,
                  html_loader=None) -> list[DocumentRecord]:
    checked_file(path)
    suffix = path.suffix.lower()
    html = html_loader is not None and suffix in {".html", ".htm"}
    if not html and suffix not in IMPORT_FORMATS | {".jsonl"}:
        raise RagError("document_format", "文档格式不受支持。")
    try:
        with path.open("rb") as stream:
            content = stream.read(MAX_DOCUMENT_BYTES + 1)
        if len(content) > MAX_DOCUMENT_BYTES:
            raise RagError("document_too_large", "文档超过大小限制。")
        digest = hashlib.sha256(content).hexdigest()
        if expected_sha and expected_sha != digest:
            raise RagError("document_hash", "原始文档哈希与来源清单不符。")
        info = dict(document_id=document_id, document_name=path.name, document_type=document_type, sha256=digest)
        if html:
            records = list(html_loader(content, info))
        elif suffix in COMPLEX_FORMATS and complex_loader is not None:
            records = list(complex_loader(suffix, content, info))
        elif suffix in WORD_FORMATS:
            records = list(word_loader(suffix, content, info))
        elif suffix in COMPLEX_FORMATS:
            raise RagError("document_parser_required", "PDF 和 Excel 需要 MinerU 解析。")
        elif suffix == ".csv":
            records = list(csv_records(content, info))
        elif suffix == ".jsonl":
            records = []
            for number, raw in enumerate(parse_jsonl(content.decode("utf-8-sig").splitlines()), 1):
                sentences = raw["sentences"]
                if not isinstance(sentences, list) or not all(isinstance(sentence, list) for sentence in sentences):
                    raise ValueError("invalid dataset sentences")
                text = "\n".join("".join(sentence) for sentence in sentences)
                record_id = raw.get("doc_key")
                if record_id is not None and (not isinstance(record_id, str) or not record_id.strip()):
                    raise ValueError("invalid record identifier")
                if text.strip():
                    records.append(DocumentRecord(**info, locator={"jsonl_record_1_based": number},
                                                  record_id=record_id, text=text, source_kind="dataset"))
        else:
            records = []
            section = None
            headings = {}
            for match in re.finditer(r"\S[^\n]*(?:\n(?!\s*\n|\s*#)[^\n]+)*", content.decode("utf-8-sig")):
                text = match.group().strip()
                title = re.match(r"^(#{1,6})[ 	]+([^\n]+)", text) if suffix == ".md" else None
                if title:
                    level = len(title[1])
                    section = title[2].strip()[:200]
                    headings = {depth: name for depth, name in headings.items() if depth < level}
                    headings[level] = section
                records.append(DocumentRecord(**info, locator={"offset": match.start()}, section=section,
                                              text=text, headings=tuple(headings.items())))
    except (BadZipFile, csv.Error, OSError, ParseError, UnicodeError, ValueError, TypeError, KeyError,
            subprocess.CalledProcessError):
        raise RagError("document_parse", "文档解析失败。") from None
    if not records:
        raise RagError("document_empty", "文档没有可索引的正文。")
    ids = [record.record_id for record in records if record.record_id is not None]
    if len(set(ids)) != len(ids):
        raise RagError("duplicate_record", "同一文档包含重复记录号。")
    return records


def matches_trace(record, trace):
    location = record.locator
    if trace["location_kind"] == "paragraph":
        excerpt = compact(trace["source_paragraph_text"])
        return "paragraph_1_based" in location and bool(excerpt and excerpt in compact(record.text))
    if trace["location_kind"] == "table_row" and str(location.get("row_1_based")) == trace["row_1_based"]:
        cells = []
        for part in trace["source_cell_text"].split(" | "):
            match = re.fullmatch(r"(\d+)[:：]\s*(.+)", part, re.S)
            if not match:
                return False
            number = int(match[1])
            if not 1 <= number <= len(record.cells) or compact(record.cells[number - 1]) != compact(match[2]):
                return False
            cells.append(number)
        return bool(cells) and len(set(cells)) == len(cells)
    return False


def source_anchors(dataset, resolver):
    # The Neo4j mention snapshot uses the held-out PURE dataset's document-level
    # inclusive token offsets. Original positions are independently bound via CSV.
    path = dataset / "test.jsonl"
    if not path.is_file():
        return {}
    checked_file(path)
    anchors = {}
    for raw in read_jsonl(path):
        ref = raw.get("doc_key")
        trace = resolver.records.get(ref)
        if not trace or not trace.get("location_kind") or not trace["sentence_id"].isdecimal():
            continue
        sentences = raw["sentences"]
        index = int(trace["sentence_id"])
        if (ref in anchors or not 0 <= index < len(sentences)
                or not isinstance(sentences[index], list)
                or not all(isinstance(token, str) and token for token in sentences[index])):
            raise RagError("source_mapping_invalid", "来源快照的句子定位无效。")
        anchors[ref] = (sum(len(sentence) for sentence in sentences[:index]), tuple(sentences[index]))
    return anchors


def load_corpus(dataset=DATASET, *, include_dataset=False, trace_file=None, word_loader=word_records,
                complex_loader=None):
    manifest = json.loads((dataset / "source_manifest.json").read_text(encoding="utf-8"))
    corpus = []
    hashes, ids = set(), set()
    for item in manifest["documents"]:
        path = (dataset / item["module_path"]).resolve()
        if not path.is_relative_to(dataset.resolve().parents[1]) or path.name != item["source_file"]:
            raise RagError("document_path", "来源清单中的文件路径无效。")
        identity = item.get("document_id", item["kind"])
        records = load_document(path, identity, item["kind"], item["sha256"],
                                word_loader=word_loader, complex_loader=complex_loader)
        if identity in ids or records[0].sha256 in hashes:
            raise RagError("duplicate_document", "来源清单包含重复文档。")
        hashes.add(records[0].sha256)
        ids.add(identity)
        corpus.extend(records)
    if include_dataset:
        splits = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["splits"]
        for split, info in splits.items():
            path = (dataset / info["file"]).resolve()
            if path.parent != dataset.resolve():
                raise RagError("document_path", "数据集清单中的文件路径无效。")
            records = load_document(path, f"hazop_dataset_{split}", "hazop_dataset")
            if records[0].sha256 in hashes:
                raise RagError("duplicate_document", "数据集包含重复文档。")
            hashes.add(records[0].sha256)
            corpus.extend(records)
    try:
        resolver = SourceResolver(trace_file=trace_file, reject_duplicates=True)
        anchors = source_anchors(dataset, resolver)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        raise RagError("source_mapping_invalid", "来源快照不可读、格式无效或包含重复记录。") from None
    candidates = defaultdict(list)
    for index, record in enumerate(corpus):
        if record.source_kind == "original":
            candidates[record.document_name, record.sha256].append(index)
    bindings = defaultdict(dict)
    for ref, trace in resolver.records.items():
        if trace["trace_status"] not in {"matched_table_row", "matched_paragraph"}:
            continue
        matches = [i for i in candidates[trace["source_file"], trace["source_sha256"]]
                   if matches_trace(corpus[i], trace)]
        if len(matches) == 1 and trace["sentence_id"].isdecimal():
            bindings[matches[0]][ref] = int(trace["sentence_id"])
    for index, refs in bindings.items():
        corpus[index] = replace(corpus[index], source_refs=tuple(sorted(refs)),
                                source_sentences=tuple(sorted(refs.items())),
                                source_anchors=tuple((ref, anchors[ref]) for ref in refs if ref in anchors))
    return corpus


def split_ranges(text, size, overlap, cells=()):
    if len(text) <= size:
        yield 0, len(text)
        return
    # Preserve whole cells where possible. Prefer sentence and clause boundaries
    # inside long fields and never split an equipment identifier.
    boundaries, cursor = [], 0
    for cell in cells:
        cursor += len(cell) + 3
        boundaries.append(min(cursor, len(text)))
    legal = set(range(len(text) + 1))
    for tag in TAG_PATTERN.finditer(text):
        legal.difference_update(range(tag.start() + 1, tag.end()))
    start = 0
    while start < len(text):
        cap = min(start + size, len(text))
        if cap == len(text):
            yield start, cap
            break
        end = next((pos for pos in reversed(boundaries) if start + size // 2 <= pos <= cap), None)
        if end is None:
            end = next((pos for pos in range(cap, start + size // 2, -1)
                        if pos in legal and text[pos - 1] in "。？！；\n，、 "), None)
        if end is None:
            end = next((pos for pos in range(cap, start, -1) if pos in legal), None)
        if end is None:
            raise RagError("chunk_boundary", "设备标识过长，无法在保留完整标识时分块。")
        yield start, end
        next_start = max(start + 1, end - overlap)
        while next_start not in legal:
            next_start += 1
        start = next_start


def chunk_records(records, size=384, overlap=48):
    if not 32 <= size <= 510 or not 0 <= overlap < size // 2:
        raise RagError("chunk_config", "分块长度或重叠量超出范围。")
    for record in records:
        content_hash = sha(record.text)
        fields, cursor = [], 0
        for index, cell in enumerate(record.cells, 1):
            label = record.columns[index - 1] if record.columns else None
            fields.append((index, cursor, cursor + len(cell), label))
            cursor += len(cell) + 3
        for start, end in split_ranges(record.text, size, overlap, record.cells):
            text = record.text[start:end]
            if not text.strip():
                continue
            metadata = {
                "locator": record.locator, "source_file": record.document_name, "sha256": record.sha256,
                "document_version": record.sha256,
                "content_hash": content_hash, "section": record.section, "process_unit": record.process_unit,
                "page": record.locator.get("page_1_based"), "equipment": sorted({tag.group().upper() for tag in TAG_PATTERN.finditer(record.text)}),
                "source_refs": list(record.source_refs), "source_sentences": dict(record.source_sentences),
                "source_anchors": {ref: [offset, list(tokens)] for ref, (offset, tokens) in record.source_anchors},
                "start": start, "end": end, "source_kind": record.source_kind,
                "cell_spans": [{"cell_1_based": number, "start": max(left, start), "end": min(right, end),
                                **({"column": label} if label else {})}
                               for number, left, right, label in fields if left < end and right > start and left < right],
            }
            if record.headings:
                metadata["headings"] = [{"level": level, "title": title} for level, title in record.headings]
            yield Chunk(stable_id(record.record_key, content_hash, start, end), record.record_key, record.document_id,
                        record.document_name, record.document_type, record.record_id, text, metadata)
