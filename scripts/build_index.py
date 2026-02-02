# scripts/build_index.py
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.rag.hybrid_index import main as hybrid_main

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_CHUNKS = str(PROJECT_ROOT / "data" / "chunks" / "chunks_v4_2_hybrid_perfect.jsonl")
DEFAULT_OUT = str(PROJECT_ROOT / "index_store")


def main():
    """hybrid_index.py CLI 래퍼"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=DEFAULT_CHUNKS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--model", default="dragonkue/multilingual-e5-small-ko-v2")
    args = ap.parse_args()

    sys.argv = ["hybrid_index.py", "build", "--chunks", args.chunks, "--out", args.out, "--model", args.model]
    hybrid_main()


if __name__ == "__main__":
    main()
