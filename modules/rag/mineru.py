"""MinerU v4 document ingestion. Signed storage requests never carry the API token."""
import io
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import replace
from zipfile import ZipFile

import requests
from bs4 import BeautifulSoup

from .documents import DocumentRecord, RagError, TABLE_LABELS, WORD_FORMATS, word_records, compact, matches_trace
from modules.neo4j.source import SourceResolver

API = "https://mineru.net/api/v4"
MAX_ZIP = 256 * 1024 * 1024


def parse_file(name, content):
    token = os.getenv("MINERU_TOKEN")
    if not token:
        raise RagError("mineru_config", "缺少 MINERU_TOKEN。")
    headers = {"Authorization": f"Bearer {token}"}

    def api(method, path, **kwargs):
        response = requests.request(method, API + path, headers=headers, timeout=45,
                                    allow_redirects=False, **kwargs)
        response.raise_for_status()
        value = response.json()
        if value["code"] != 0:
            raise RagError("mineru_api", f"MinerU 拒绝请求（业务码 {value['code']}）。")
        return value["data"]

    try:
        task = api("POST", "/file-urls/batch", json={"files": [{"name": name}], "model_version": "vlm"})
        upload, = task["file_urls"]
        if not upload.startswith("https://"):
            raise ValueError
        response = requests.put(upload, data=content, timeout=120, allow_redirects=False)
        if not 200 <= response.status_code < 300:
            raise RagError("mineru_upload", f"MinerU 文件上传失败（HTTP {response.status_code}）。")
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            result = api("GET", "/extract-results/batch/" + task["batch_id"])["extract_result"]
            if result and result[0]["state"] == "failed":
                raise RagError("mineru_parse", "MinerU 文档解析任务失败。")
            if result and result[0]["state"] == "done":
                break
            time.sleep(5)
        else:
            raise RagError("mineru_timeout", "MinerU 在 30 分钟内未完成解析。")
        url = result[0]["full_zip_url"]
        if not url.startswith("https://"):
            raise ValueError
        with requests.get(url, stream=True, timeout=90) as download, io.BytesIO() as blob:
            download.raise_for_status()
            for part in download.iter_content(1024 * 1024):
                blob.write(part)
                if blob.tell() > MAX_ZIP:
                    raise ValueError
            with ZipFile(blob) as archive:
                member, = [i for i in archive.infolist() if i.filename.endswith("_content_list.json")]
                if member.file_size > 64 * 1024 * 1024:
                    raise ValueError
                blocks = json.loads(archive.read(member))
                if not isinstance(blocks, list) or not all(isinstance(block, dict) for block in blocks):
                    raise ValueError("invalid MinerU content list")
                return blocks
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else "连接失败"
        raise RagError("mineru_network", f"MinerU 请求失败（{status}）。") from None


def parsed_records(blocks, info, *, basis="mineru"):
    section = None
    headings = {}
    for position, block in enumerate(blocks, 1):
        if not isinstance(block.get("type"), str):
            raise ValueError("invalid MinerU block")
        locator = {"basis": basis, "block_1_based": position}
        if block.get("context_incomplete"):
            locator["context_incomplete"] = True
        if isinstance(block.get("page_idx"), int):
            locator["page_1_based"] = block["page_idx"] + 1
        if block["type"] == "table":
            rows = BeautifulSoup(block["table_body"], "html.parser").select("tr")
            if not rows:
                raise RagError("mineru_table", "MinerU 返回了无法读取的表格。")
            columns = ()
            for number, row in enumerate(rows, 1):
                nodes = row.find_all(["td", "th"], recursive=False)
                cells = tuple(node.get_text(separator="\n", strip=True) for node in nodes)
                if number == 1 and (TABLE_LABELS.intersection(cells) or nodes and all(node.name == "th" for node in nodes)):
                    columns = cells
                if any(node.get("colspan", "1") != "1" or node.get("rowspan", "1") != "1" for node in nodes):
                    columns = ()
                labels = columns if len(columns) == len(cells) else ()
                if any(cells):
                    unit = dict(zip(labels, cells)).get("单元名称") if number > 1 else None
                    yield DocumentRecord(**info, locator={**locator, "parsed_row_1_based": number},
                                         cells=cells, columns=labels, text=" | ".join(cells), section=section, process_unit=unit,
                                         headings=tuple(headings.items()))
        else:
            text = block.get("text", "")
            if block["type"] == "list":
                text = "\n".join(block.get("list_items", []))
            if not isinstance(text, str):
                raise ValueError("invalid MinerU text")
            if text.strip():
                level = block.get("text_level")
                if type(level) is int and level > 0:
                    section = text.strip()[:200]
                    headings = {depth: title for depth, title in headings.items() if depth < level}
                    headings[level] = section
                yield DocumentRecord(**info, locator=locator, text=text, section=section,
                                     headings=tuple(headings.items()))


def mineru_records(suffix, content, info, *, preserve_kg_anchors=True):
    parsed = parsed_records(parse_file(info["document_name"], content), info)
    if suffix not in WORD_FORMATS:
        for record in parsed:
            yield replace(record, source_kind="mineru_unverified")
        return
    parsed = list(parsed)

    # Word coordinates used by the KG predate MinerU. Reconcile unique complete
    # rows/paragraphs in both representations; keep original paragraph boundaries.
    def signature(record):
        if record.cells:
            return ("table", *(compact(cell) for cell in record.cells))
        return ("paragraph", compact(record.text))

    originals = defaultdict(list)
    native = list(word_records(suffix, content, info))
    for original in native:
        originals[signature(original)].append(original)
    frequencies = Counter(map(signature, parsed))
    linked = set()
    for record in parsed:
        key = signature(record)
        matches = originals.get(key, [])
        if frequencies[key] == 1 and len(matches) == 1:
            original = matches[0]
            linked.add(original.record_key)
            yield replace(original, locator={**record.locator, **original.locator}, headings=record.headings)
        else:
            yield replace(record, source_kind="mineru_unverified")

    if not preserve_kg_anchors:
        return

    # Preserve the KG's separately verified historical Word anchors if MinerU
    # reflowed a table or paragraph and the full record could not be aligned.
    for trace in SourceResolver(reject_duplicates=True).records.values():
        if (trace["source_sha256"] != info["sha256"] or trace["source_file"] != info["document_name"]
                or trace["trace_status"] not in {"matched_table_row", "matched_paragraph"}):
            continue
        matches = [row for row in native if matches_trace(row, trace)]
        if len(matches) == 1 and matches[0].record_key not in linked:
            original = matches[0]
            linked.add(original.record_key)
            yield original
