import argparse
import json
import re
from dotenv import load_dotenv
from modules.rag.documents import ROOT
from ..phase1.database import database
from .answer import answer


def main():
    parser = argparse.ArgumentParser(description="按图谱证据回答问题")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--context-bytes", type=int, default=9000)
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{32}", args.scope) or args.context_bytes <= 0:
        parser.error("请检查 scope 和上下文字节预算")
    load_dotenv(ROOT / ".env")
    with database(ROOT / ".rag-index/online-kg" / args.scope, False) as db:
        for query in args.questions:
            print(json.dumps(dict(query=query, **answer(db, args.scope, query, budget=args.context_bytes)),
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
