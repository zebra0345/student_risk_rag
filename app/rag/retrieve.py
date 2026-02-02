# app/rag/retrieve.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from sentence_transformers import SentenceTransformer

from app.core.logger import get_logger
from app.rag.hybrid_index import (
    load_chunks,
    build_bm25,
    build_embeddings_and_index,
    save_store,
    load_store,
    bm25_topk,
    embed_topk,
    rrf_fusion,
    VectorIndex,
)

logger = get_logger("retrieve")


_REQUIRED_STORE_FILES = ["meta.json", "bm25.pkl", "embeddings.npy"]


def is_store_ready(store_dir: Path) -> bool:
    """index_store가 완성된 상태인지 확인"""
    if not store_dir.exists() or not store_dir.is_dir():
        return False
    for name in _REQUIRED_STORE_FILES:
        if not (store_dir / name).exists():
            return False
    return True


def build_store_if_missing(store_dir: Path, chunks_path: Path, embed_model: str) -> None:
    """인덱스가 없거나 불완전하면 chunks jsonl로부터 재생성"""
    if is_store_ready(store_dir):
        return

    if not chunks_path.exists():
        raise RuntimeError(
            f"인덱스를 만들려면 chunks 파일이 필요합니다.\n"
            f"chunks_path={chunks_path}\n"
            f"(data/chunks/ 아래에 chunks_v4_2_hybrid_perfect.jsonl가 있어야 함)"
        )

    logger.info(f"인덱스 빌드 시작: {chunks_path}")
    chunks = load_chunks(str(chunks_path))
    bm25, tokenized_corpus = build_bm25(chunks)
    vector_index, dim = build_embeddings_and_index(chunks, embed_model)
    save_store(str(store_dir), chunks, bm25, tokenized_corpus, vector_index, dim)

    logger.info(f"인덱스 빌드 완료: chunks={len(chunks)}, dim={dim}, faiss={vector_index.use_faiss}")


@dataclass
class RetrieverConfig:
    store_dir: Path
    embed_model: str
    bm25_k: int = 8
    emb_k: int = 8
    out_n: int = 10


class HybridRetriever:
    """FastAPI 서버용 캐시형 리트리버"""

    def __init__(self, cfg: RetrieverConfig):
        self.cfg = cfg
        self._chunks: Optional[List[Dict[str, Any]]] = None
        self._bm25 = None
        self._vector_index: Optional[VectorIndex] = None
        self._model: Optional[SentenceTransformer] = None

    def load(self) -> None:
        chunks, bm25, vector_index = load_store(str(self.cfg.store_dir), self.cfg.embed_model)
        model = SentenceTransformer(self.cfg.embed_model)

        self._chunks = chunks
        self._bm25 = bm25
        self._vector_index = vector_index
        self._model = model

    def ready(self) -> bool:
        return all([self._chunks, self._bm25, self._vector_index, self._model])

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        if not self.ready():
            raise RuntimeError("HybridRetriever not initialized. Call load() at startup.")

        assert self._chunks is not None
        assert self._bm25 is not None
        assert self._vector_index is not None
        assert self._model is not None

        bm25_hits = bm25_topk(self._bm25, query, self.cfg.bm25_k)
        emb_hits = embed_topk(self._model, self._vector_index, query, self.cfg.emb_k)

        fused_ids = rrf_fusion(bm25_hits, emb_hits)[: self.cfg.out_n]

        bm25_map = {i: s for i, s in bm25_hits}
        emb_map = {i: s for i, s in emb_hits}

        results: List[Dict[str, Any]] = []
        for idx in fused_ids:
            c = self._chunks[idx]
            results.append({
                "rank": len(results) + 1,
                "idx": idx,
                "chunk_id": c["chunk_id"],
                "pages": [c["page_start"], c["page_end"]],
                "type": c["type"],
                "section": c["section"],
                "bm25_score": float(bm25_map.get(idx, 0.0)),
                "embed_score": float(emb_map.get(idx, 0.0)),
                "search_text": (c.get("search_text") or "")[:600],
                "text": c.get("text") or "",
            })
        return results


_RETRIEVER: Optional[HybridRetriever] = None


def init_retriever(cfg: RetrieverConfig) -> HybridRetriever:
    global _RETRIEVER
    r = HybridRetriever(cfg)
    r.load()
    _RETRIEVER = r
    return r


def retrieve_candidates(query: str) -> List[Dict[str, Any]]:
    if _RETRIEVER is None or not _RETRIEVER.ready():
        raise RuntimeError("Retriever is not initialized.")
    return _RETRIEVER.retrieve(query)
