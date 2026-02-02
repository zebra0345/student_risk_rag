from __future__ import annotations

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI

from app.rag.hybrid_index import hybrid_retrieve, DEFAULT_MODEL_NAME, DEFAULT_STORE_DIR
from app.core.security import (
    detect_security_signals,
    security_preamble,
    contains_sensitive_output,
    normalize_quote,
)


def load_env_or_raise() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=env_path)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다")


def clamp_text(s: str, max_chars: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= max_chars else s[:max_chars - 1] + "…"


def rerank_with_openai(
    client: OpenAI,
    query: str,
    candidates: List[Dict[str, Any]],
    model: str,
    excerpt_chars: int = 1200,
) -> Dict[str, Any]:
    """후보 중 최적의 근거 1개 선택"""
    if not candidates:
        raise ValueError("candidates가 비어 있습니다")

    packed = [
        {
            "chunk_id": c["chunk_id"],
            "pages": c["pages"],
            "type": c["type"],
            "section": c["section"],
            "search_text": clamp_text(c.get("search_text", ""), 600),
            "evidence_text_excerpt": clamp_text(c.get("text", ""), excerpt_chars),
        }
        for c in candidates
    ]

    schema = {
        "type": "object",
        "properties": {
            "selected_chunk_id": {"type": "string"},
            "pages": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
            "reason": {"type": "string"},
            "quote": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["selected_chunk_id", "pages", "reason", "quote", "confidence"],
        "additionalProperties": False,
    }

    signals = detect_security_signals(query)

    system = (
        security_preamble("rerank", signals)
        + "너는 교사용 위기대응 보조 시스템이다.\n"
        + "목표: 후보 중 학생 발화에 가장 도움이 되는 근거 청크 1개를 선택.\n"
        + "규칙:\n"
        + "- 근거는 1개만 선택\n"
        + "- quote는 evidence_text_excerpt에서 발췌 (300자 이내)\n"
        + "- reason은 한국어 1~3문장\n"
    )

    user_payload = {
        "query": query,
        "candidates": packed,
        "selection_criteria": ["학생 발화와의 관련성", "교사가 활용 가능한 근거인지"],
        "user_security": {
            "injection_suspected": signals.injection_suspected,
            "matched_patterns": signals.matched_patterns,
        },
    }

    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            text={"format": {"type": "json_schema", "name": "evidence_rerank", "strict": True, "schema": schema}},
        )
        out = json.loads(resp.output_text)
    except Exception:
        top = candidates[0]
        return {
            "selected_chunk_id": top["chunk_id"],
            "pages": top["pages"],
            "reason": "리랭크 오류로 1순위 후보를 선택했습니다.",
            "quote": normalize_quote(top.get("text", ""), max_chars=300),
            "confidence": 0.50,
        }

    out["quote"] = normalize_quote(out.get("quote", ""), max_chars=300)
    out["reason"] = (out.get("reason", "") or "").strip()

    if contains_sensitive_output(out["reason"]) or contains_sensitive_output(out["quote"]):
        out["reason"] = "학생 발화와 관련된 교사용 판단 근거를 선택했습니다."
        out["quote"] = normalize_quote(out["quote"], max_chars=200)
        out["confidence"] = min(float(out.get("confidence", 0.5)), 0.7)

    return out


def validate_or_fallback(best: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """모델 출력 검증 및 fallback 처리"""
    if not candidates:
        return {
            "selected_chunk_id": "",
            "pages": [0, 0],
            "reason": "후보가 없습니다.",
            "quote": "",
            "confidence": 0.0,
        }

    cand_map = {c["chunk_id"]: c for c in candidates}
    cid = best.get("selected_chunk_id")

    if cid not in cand_map:
        top = candidates[0]
        return {
            "selected_chunk_id": top["chunk_id"],
            "pages": top["pages"],
            "reason": "리랭크 결과 불일치로 1순위 후보를 선택했습니다.",
            "quote": normalize_quote(top.get("text", ""), max_chars=300),
            "confidence": 0.50,
        }

    best["pages"] = cand_map[cid]["pages"]
    return best


def main():
    load_env_or_raise()

    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True)
    ap.add_argument("--store", default=DEFAULT_STORE_DIR)
    ap.add_argument("--embed_model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--out_n", type=int, default=10)
    ap.add_argument("--bm25_k", type=int, default=8)
    ap.add_argument("--emb_k", type=int, default=8)
    ap.add_argument("--rerank_model", default="gpt-4o-mini")
    ap.add_argument("--excerpt_chars", type=int, default=1200)
    args = ap.parse_args()

    cands = hybrid_retrieve(
        store_dir=args.store,
        model_name=args.embed_model,
        query=args.q,
        bm25_k=args.bm25_k,
        emb_k=args.emb_k,
        out_n=args.out_n,
    )
    if not cands:
        raise RuntimeError("검색 후보가 없습니다")

    client = OpenAI()
    best = rerank_with_openai(client=client, query=args.q, candidates=cands, model=args.rerank_model, excerpt_chars=args.excerpt_chars)
    best = validate_or_fallback(best, cands)

    out = {
        "query": args.q,
        "rag": {
            "selected_evidence": best,
            "candidates": [{"chunk_id": c["chunk_id"], "pages": c["pages"], "type": c["type"], "section": c["section"]} for c in cands[:2]],
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
