from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_STORE_DIR = ROOT_DIR / "index_store"
DEFAULT_CHUNKS_PATH = ROOT_DIR / "data" / "chunks" / "chunks_v4_2_hybrid_perfect.jsonl"

DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "dragonkue/multilingual-e5-small-ko-v2")
DEFAULT_BM25_K = int(os.getenv("BM25_K", "8"))
DEFAULT_EMB_K = int(os.getenv("EMB_K", "8"))
DEFAULT_OUT_N = int(os.getenv("OUT_N", "10"))

DEFAULT_STUDENT_MODEL = os.getenv("STUDENT_MODEL", "gpt-4o-mini")
DEFAULT_RERANK_MODEL = os.getenv("RERANK_MODEL", "gpt-4o-mini")
DEFAULT_RISK_MODEL = os.getenv("RISK_MODEL", "gpt-4o-mini")


@dataclass(frozen=True)
class AppConfig:
    store_dir: Path = DEFAULT_STORE_DIR
    chunks_path: Path = DEFAULT_CHUNKS_PATH
    embed_model: str = DEFAULT_EMBED_MODEL
    bm25_k: int = DEFAULT_BM25_K
    emb_k: int = DEFAULT_EMB_K
    out_n: int = DEFAULT_OUT_N
    student_model: str = DEFAULT_STUDENT_MODEL
    rerank_model: str = DEFAULT_RERANK_MODEL
    risk_model: str = DEFAULT_RISK_MODEL
