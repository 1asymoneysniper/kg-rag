import csv
import hashlib
import json
import argparse
from pathlib import Path


class SourceResolver:
    def __init__(self, project_root=None, trace_file=None, *, reject_duplicates=False):
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.trace_file = Path(trace_file or Path(__file__).with_name("sources") / "hazop_record_trace.csv")
        self.records = {}
        with self.trace_file.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                ref = row["doc_key"]
                if reject_duplicates and ref in self.records:
                    raise ValueError("duplicate doc_key in source trace")
                self.records[ref] = row

    def resolve(self, doc_key):
        record = self.records.get(doc_key)
        if record is None:
            raise KeyError(f"unknown doc_key: {doc_key}")
        source_file = record.get("source_file") or None
        path = self.project_root / source_file if source_file else None
        return {
            **record,
            "source_path": str(path) if path else None,
            "source_exists": path.is_file() if path else False,
        }

    def verify_hash(self, doc_key):
        resolved = self.resolve(doc_key)
        if not resolved["source_exists"] or not resolved.get("source_sha256"):
            return False
        digest = hashlib.sha256(Path(resolved["source_path"]).read_bytes()).hexdigest()
        return digest == resolved["source_sha256"]


def main():
    parser = argparse.ArgumentParser(description="Resolve a HAZOP record to its original document")
    parser.add_argument("doc_key")
    parser.add_argument("--project-root")
    parser.add_argument("--verify-hash", action="store_true")
    args = parser.parse_args()
    resolver = SourceResolver(project_root=args.project_root)
    result = resolver.resolve(args.doc_key)
    if args.verify_hash:
        result["hash_matches"] = resolver.verify_hash(args.doc_key)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
