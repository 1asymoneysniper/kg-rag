#!/usr/bin/env python3
"""Project-local RE-HOC entrypoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent


def resolve_path(value, config_path):
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def main():
    parser = argparse.ArgumentParser(description="Run the packaged RE-HOC model")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--config", default=str(MODULE_DIR / "module_config.json"))
    parser.add_argument("--encoder")
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    encoder = Path(args.encoder).resolve() if args.encoder else resolve_path(config["encoder"], config_path)
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else resolve_path(config["checkpoint"], config_path)
    command = [
        sys.executable,
        str(MODULE_DIR / "predict.py"),
        "--input-file", str(Path(args.input_file).resolve()),
        "--encoder", str(encoder),
        "--checkpoint", str(checkpoint),
        "--output-file", str(Path(args.output_file).resolve()),
        "--span-source", config.get("span_source", "predicted"),
        "--batch-size", str(args.batch_size or config.get("batch_size", 8)),
        "--max-length", str(config.get("max_length", 256)),
    ]
    raise SystemExit(subprocess.call(command, cwd=MODULE_DIR))


if __name__ == "__main__":
    main()
