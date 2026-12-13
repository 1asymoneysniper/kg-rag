"""Build a scoped KG from documents, independent of the online QA endpoint."""
import argparse
import json
from pathlib import Path
from uuid import UUID, uuid4

from dotenv import load_dotenv

from modules.rag.documents import ROOT
from .clean import MODEL, clean
from .database import database
from .extract import encode, extract
from .graph import assemble, publish
from .viewer import render


def canonical(item):
    return json.dumps(item, sort_keys=True, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--session", type=UUID, default=uuid4())
    parser.add_argument("--batch", type=UUID, default=uuid4())
    parser.add_argument("--embedded", action="store_true", help="Use a dedicated persistent local Neo4j store")
    parser.add_argument("--candidate", action="store_true", help="Explicitly publish unreviewed candidates")
    parser.add_argument("--clean-only", action="store_true", help="Cache DashScope decisions without publishing")
    args = parser.parse_args()
    if args.candidate and args.clean_only:
        parser.error("--candidate and --clean-only are mutually exclusive")
    load_dotenv(ROOT / ".env")
    cache = ROOT / ".rag-index/online-kg"
    cache.mkdir(exist_ok=True, parents=True)
    rows = extract(args.files, cache)
    mode = "candidate" if args.candidate else MODEL
    if not args.candidate:
        clean(rows, cache)
    if args.clean_only:
        return
    graph = assemble(rows, str(args.session), str(args.batch), mode)
    output = cache / graph["scope"]
    output.mkdir(exist_ok=True)
    with database(output, args.embedded) as db:
        snapshot = publish(db, graph)
    for key in ("nodes", "edges", "chunks", "mentions"):
        if sorted(map(canonical, snapshot[key])) != sorted(map(canonical, graph[key])):
            raise RuntimeError(f"Neo4j 回读不一致 {key}")
    (output / "graph.json").write_text(encode(graph))
    snapshot.update({k: graph[k] for k in ("mode", "scope", "session", "batch")})
    (output / "snapshot.json").write_text(encode(snapshot))
    render(snapshot, output / "graph.html")
    print(output, {key: len(graph[key]) for key in ("nodes", "edges", "mentions", "chunks")})


if __name__ == "__main__":
    main()
