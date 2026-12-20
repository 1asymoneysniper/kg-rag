"""Audit old snapshots; migrate verified source documents only on explicit request."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import HTTPException

from modules.api import catalog
from modules.online_kg.phase1.extract import fragments
from modules.rag.documents import ROOT


def audit(folder, originals):
    records = json.loads((folder / "records.json").read_text())
    groups = {}
    for chunk in records["chunks"].values():
        source = json.loads(chunk["source"])
        key = source["source_file"], source["sha256"]
        groups.setdefault(key, set()).add(
            (source["record_key"], source["start"], source["end"], chunk["text"])
        )
    for (name, digest), expected in groups.items():
        path = originals / Path(name).name
        valid = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        yield path, expected, valid


def migrate(originals, kb, apply):
    catalog.initialize()
    seen = set()
    for folder in sorted((ROOT / ".rag-index/session-kg").glob("*/*/records.json")):
        for path, expected, valid in audit(folder.parent, originals):
            key = (path, frozenset(expected))
            if key in seen:
                print(folder.parent.name, "重复批次，跳过")
                continue
            seen.add(key)
            if not valid:
                print(folder.parent.name, "待核对原文件或哈希")
                continue
            if not apply:
                print(folder.parent.name, "哈希匹配", len(expected), "片段")
                continue
            actual = {
                (c.record_key, c.metadata["start"], c.metadata["end"], c.text) for c, _ in fragments([path])
            }
            if expected != actual:
                print(folder.parent.name, "分块位置与原文不一致，待核对")
                continue
            try:
                (row,) = catalog.register(kb, str(uuid4()), [path])
            except HTTPException as exc:
                if exc.status_code != 409:
                    raise
                print(folder.parent.name, "已有相同版本")
                continue
            catalog.process(row)
            with catalog.db() as con:
                result = catalog.document(con, kb, row["id"])
            print(folder.parent.name, result["stage"], result["review"], result["error"])


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path, default=ROOT)
    parser.add_argument("--kb", type=UUID, default=UUID(catalog.DEFAULT))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    migrate(args.originals, str(args.kb), args.apply)
