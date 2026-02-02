"""
Hybrid RAG Index (BM25 + E5 Embedding + RRF Fusion)
- BM25: 키워드 검색 (Kiwi 형태소 분석)
- E5: 의미 검색 (dragonkue/multilingual-e5-small-ko-v2)
- RRF: 랭크 기반 융합
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import re
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("hybrid_index")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_NAME = "dragonkue/multilingual-e5-small-ko-v2"
DEFAULT_CHUNKS_PATH = str(PROJECT_ROOT / "data" / "chunks" / "chunks_v4_2_hybrid_perfect.jsonl")
DEFAULT_STORE_DIR = str(PROJECT_ROOT / "index_store")

_KIWI = None


def tokenize_ko(text: str) -> List[str]:
    """한국어 토큰화 (Kiwi 또는 정규식 fallback)"""
    text = (text or "").strip()
    if not text:
        return []

    global _KIWI
    try:
        if _KIWI is None:
            from kiwipiepy import Kiwi
            _KIWI = Kiwi()
        return [tok.form for tok in _KIWI.tokenize(text)]
    except Exception:
        return re.findall(r"[가-힣A-Za-z0-9]+", text)


@dataclass
class Chunk:
    chunk_id: str
    page_start: int
    page_end: int
    type: str
    section: str
    stage: str
    text: str
    search_text: str
    tags: List[str]


def load_chunks(jsonl_path: str) -> List[Chunk]:
    """JSONL 파일에서 청크 로드"""
    chunks: List[Chunk] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            chunks.append(Chunk(
                chunk_id=o["chunk_id"],
                page_start=o["page_start"],
                page_end=o["page_end"],
                type=o["type"],
                section=o["section"],
                stage=o["stage"],
                text=o["text"],
                search_text=o["search_text"],
                tags=o.get("tags", []),
            ))
    return chunks


def build_bm25(chunks: List[Chunk]) -> Tuple[BM25Okapi, List[List[str]]]:
    """BM25 인덱스 생성"""
    tokenized_corpus = [tokenize_ko(c.search_text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


class VectorIndex:
    """벡터 검색 인덱스 (FAISS 또는 numpy fallback)"""

    def __init__(self, embeddings: np.ndarray, use_faiss: bool, faiss_index=None):
        self.embeddings = embeddings
        self.use_faiss = use_faiss
        self.faiss_index = faiss_index

    def search(self, q_emb: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        if self.use_faiss and self.faiss_index is not None:
            q = q_emb.reshape(1, -1).astype(np.float32)
            scores, ids = self.faiss_index.search(q, top_k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

        scores = self.embeddings @ q_emb
        idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in idx]


def build_embeddings_and_index(chunks: List[Chunk], model_name: str) -> Tuple[VectorIndex, int]:
    """E5 임베딩 생성 및 인덱스 구축"""
    model = SentenceTransformer(model_name)
    passages = [f"passage: {c.search_text}" for c in chunks]

    doc_emb = model.encode(passages, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    doc_emb = np.asarray(doc_emb, dtype=np.float32)
    dim = doc_emb.shape[1]

    try:
        import faiss
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(doc_emb)
        return VectorIndex(doc_emb, use_faiss=True, faiss_index=faiss_index), dim
    except Exception:
        return VectorIndex(doc_emb, use_faiss=False, faiss_index=None), dim


def save_store(store_dir: str, chunks: List[Chunk], bm25: BM25Okapi, tokenized_corpus: List[List[str]], vector_index: VectorIndex, embed_dim: int):
    """인덱스 저장"""
    os.makedirs(store_dir, exist_ok=True)

    meta = {
        "embed_dim": embed_dim,
        "model_name": DEFAULT_MODEL_NAME,
        "chunks": [
            {
                "chunk_id": c.chunk_id, "page_start": c.page_start, "page_end": c.page_end,
                "type": c.type, "section": c.section, "stage": c.stage,
                "tags": c.tags, "text": c.text, "search_text": c.search_text,
            }
            for c in chunks
        ]
    }
    with open(os.path.join(store_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(store_dir, "bm25.pkl"), "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, f)

    np.save(os.path.join(store_dir, "embeddings.npy"), vector_index.embeddings)

    if vector_index.use_faiss and vector_index.faiss_index is not None:
        try:
            import faiss
            faiss.write_index(vector_index.faiss_index, os.path.join(store_dir, "faiss.index"))
        except Exception:
            pass


def load_store(store_dir: str, model_name: str) -> Tuple[List[Dict[str, Any]], BM25Okapi, VectorIndex]:
    """인덱스 로드"""
    with open(os.path.join(store_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    chunks = meta["chunks"]

    with open(os.path.join(store_dir, "bm25.pkl"), "rb") as f:
        obj = pickle.load(f)
        bm25: BM25Okapi = obj["bm25"]

    embeddings = np.load(os.path.join(store_dir, "embeddings.npy")).astype(np.float32)

    faiss_index = None
    use_faiss = False
    faiss_path = os.path.join(store_dir, "faiss.index")
    if os.path.exists(faiss_path):
        try:
            import faiss
            faiss_index = faiss.read_index(faiss_path)
            use_faiss = True
        except Exception:
            pass

    return chunks, bm25, VectorIndex(embeddings, use_faiss=use_faiss, faiss_index=faiss_index)


def bm25_topk(bm25: BM25Okapi, query: str, k: int) -> List[Tuple[int, float]]:
    q_tokens = tokenize_ko(query)
    scores = bm25.get_scores(q_tokens)
    idx = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in idx]


def embed_topk(model: SentenceTransformer, vector_index: VectorIndex, query: str, k: int) -> List[Tuple[int, float]]:
    q_text = f"query: {query}"
    q_emb = model.encode([q_text], normalize_embeddings=True)
    q_emb = np.asarray(q_emb[0], dtype=np.float32)
    return vector_index.search(q_emb, top_k=k)


def rrf_fusion(bm25_hits: List[Tuple[int, float]], emb_hits: List[Tuple[int, float]], k: int = 60) -> List[int]:
    """Reciprocal Rank Fusion"""
    scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(emb_hits, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return [i for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def hybrid_retrieve(store_dir: str, model_name: str, query: str, bm25_k: int = 8, emb_k: int = 8, out_n: int = 10) -> List[Dict[str, Any]]:
    """하이브리드 검색 (BM25 + Embedding + RRF)"""
    chunks, bm25, vector_index = load_store(store_dir, model_name)
    model = SentenceTransformer(model_name)

    bm25_hits = bm25_topk(bm25, query, bm25_k)
    emb_hits = embed_topk(model, vector_index, query, emb_k)

    fused = rrf_fusion(bm25_hits, emb_hits)[:out_n]
    bm25_map = {i: s for i, s in bm25_hits}
    emb_map = {i: s for i, s in emb_hits}

    results = []
    for idx in fused:
        c = chunks[idx]
        results.append({
            "rank": len(results) + 1,
            "idx": idx,
            "chunk_id": c["chunk_id"],
            "pages": [c["page_start"], c["page_end"]],
            "type": c["type"],
            "section": c["section"],
            "bm25_score": float(bm25_map.get(idx, 0.0)),
            "embed_score": float(emb_map.get(idx, 0.0)),
            "search_text": c["search_text"][:500],
            "text": c["text"],
        })
    return results


def cmd_build(args):
    chunks = load_chunks(args.chunks)
    bm25, tokenized_corpus = build_bm25(chunks)
    vector_index, dim = build_embeddings_and_index(chunks, args.model)
    save_store(args.out, chunks, bm25, tokenized_corpus, vector_index, dim)
    print(f"[BUILD] {len(chunks)} chunks, dim={dim}, faiss={vector_index.use_faiss}")


def cmd_query(args):
    results = hybrid_retrieve(args.store, args.model, args.q, args.bm25_k, args.emb_k, args.out_n)
    print(f"[QUERY] {args.q}")
    for r in results:
        print(f"  [{r['rank']}] {r['chunk_id']} p{r['pages']} {r['type']}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--chunks", default=DEFAULT_CHUNKS_PATH)
    pb.add_argument("--out", default=DEFAULT_STORE_DIR)
    pb.add_argument("--model", default=DEFAULT_MODEL_NAME)
    pb.set_defaults(func=cmd_build)

    pq = sub.add_parser("query")
    pq.add_argument("--store", default=DEFAULT_STORE_DIR)
    pq.add_argument("--model", default=DEFAULT_MODEL_NAME)
    pq.add_argument("--q", required=True)
    pq.add_argument("--bm25_k", type=int, default=8)
    pq.add_argument("--emb_k", type=int, default=8)
    pq.add_argument("--out_n", type=int, default=10)
    pq.set_defaults(func=cmd_query)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
