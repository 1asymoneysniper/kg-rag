"""Batch extraction with document-local, reversible character offsets."""
import hashlib
import json
import os
import subprocess
import sys
import unicodedata
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from modules.data_processing.pipeline import hoc_output_to_graph_records
from modules.rag.documents import ROOT, TAG_PATTERN, chunk_records, load_document, stable_id


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def fragments(paths):
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        options = {}
        if path.suffix.lower() in {".pdf", ".xls", ".xlsx"}:
            from modules.rag.mineru import mineru_records
            options["complex_loader"] = partial(mineru_records, preserve_kg_anchors=False)
        if path.suffix.lower() in {".html", ".htm"}:
            from modules.rag.online import html_records
            options["html_loader"] = html_records
        records = load_document(path, stable_id(path.name, digest), "online_document", digest, **options)
        print(path.name, len(records), "records", flush=True)
        for chunk in chunk_records(records, size=220, overlap=28):
            positions = [i for i, c in enumerate(chunk.text)
                         if not c.isspace() and not unicodedata.category(c).startswith("C") and c != "�"]
            if positions:
                yield chunk, positions


def run_models(records, directory):
    source = directory / "input.jsonl"
    source.write_text("".join(encode(r) + "\n" for r in records), encoding="utf-8")
    for script in ("sbcha/predict.py", "hoc/run.py"):
        output = directory / (script.split("/")[0] + ".jsonl")
        subprocess.run([os.getenv("HAZOP_MODEL_PYTHON", sys.executable),
                        str(ROOT / "modules" / script), "--input-file", str(source),
                        "--output-file", str(output)], check=True)
        source = output
    return {r["doc_key"]: r for r in map(json.loads, source.read_text().splitlines())}


def extract(paths, cache, update=None):
    chunks = list(fragments(paths))
    if update:
        update("extracting")
    inputs = {}
    for chunk, positions in chunks:
        tokens = [chunk.text[i] for i in positions]
        key = stable_id(tokens)
        inputs[key] = dict(doc_key=key, sentences=[tokens], ner=[[]], relations=[[]])
    print(len(chunks), "fragments,", len(inputs), "unique inputs", flush=True)
    ordered = sorted(inputs.values(), key=lambda row: len(row["sentences"][0]))
    predictions = {}
    for start in range(0, len(ordered), 500):
        group = ordered[start:start + 500]
        key = stable_id("sbcha-hoc-v1", [row["doc_key"] for row in group])
        output = cache / (key + ".json")
        if not output.exists():
            with TemporaryDirectory(dir=cache) as directory:
                results = run_models(group, Path(directory))
            if results.keys() != {row["doc_key"] for row in group}:
                raise ValueError("模型输出与输入记录不匹配")
            temp = output.with_suffix(".part")
            temp.write_text(encode(results))
            temp.replace(output)
        predictions.update(json.loads(output.read_text()))
        print(len(predictions), "/", len(inputs), flush=True)
    rows = []
    for chunk, positions in chunks:
        key = stable_id([chunk.text[i] for i in positions])
        record = predictions[key]
        if record["sentences"] != inputs[key]["sentences"]:
            raise ValueError("模型修改了原文字符")
        nodes, edges = hoc_output_to_graph_records(record)
        index = {node["id"]: i for i, node in enumerate(nodes)}
        mentions = []
        tags = list(TAG_PATTERN.finditer(chunk.text))
        for node in nodes:
            start, end = positions[node["start"]], positions[node["end"]] + 1
            if node["entity_type"] == "EQUN":
                for tag in tags:
                    if tag.start() <= start and end <= tag.end():
                        start, end = tag.span()
                        break
            mentions.append([node["entity_type"], chunk.text[start:end], start, end])
        triples = [[index[e["start_id"]], e["relation_type"], index[e["end_id"]]] for e in edges]
        rows.append(dict(text=chunk.text, source=chunk.source(), entities=mentions, triples=triples))
    return rows
