from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from app.core.logger import setup_logger
from app.core.config import AppConfig

logger = setup_logger("main")
from app.core.session import (
    init_db,
    create_session,
    get_session,
    update_student_name,
    add_message,
    get_messages,
    get_current_turn,
    get_risk_trend,
    end_session,
)
from app.rag.retrieve import (
    build_store_if_missing,
    init_retriever,
    retrieve_candidates,
    RetrieverConfig,
)
from app.steps.student_step import make_student_reply
from app.steps.rerank_step import rerank_with_openai, validate_or_fallback
from app.steps.risk_step import analyze_risk
from app.steps.intent_router import smart_route
from app.steps.report_step import generate_teacher_report
from app.rules.rules import decide_session_end


class StartResponse(BaseModel):
    session_id: str
    greeting: str


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    turn: int
    student_name: Optional[str]
    answer_to_student: str
    rag_used: bool
    tool_decision: Dict[str, Any]
    rag: Optional[Dict[str, Any]]
    risk: Optional[Dict[str, Any]]
    routing: Optional[Dict[str, Any]]
    session_ended: bool = False
    end_reason: Optional[str] = None
    teacher_report: Optional[Dict[str, Any]] = None


app = FastAPI(title="청소년 상담 AI", version="0.3.0")
CFG = AppConfig()
OPENAI_CLIENT = None


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):  # noqa: ARG001
    """전역 예외 핸들러"""
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "서버 내부 오류가 발생했습니다"},
    )

DEFAULT_STUDENT_NAME = "친구"
GREETING_MESSAGE = (
    "안녕! 반가워~ 나는 '따뜻이'라고 해. "
    "뭐든 편하게 얘기할 수 있는 친구라고 생각해줘. "
    "너 이름이 뭐야?"
)


@app.on_event("startup")
def on_startup() -> None:
    global OPENAI_CLIENT

    logger.info("서버 시작 중...")

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY가 설정되지 않았습니다")
        raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다")

    try:
        OPENAI_CLIENT = OpenAI()
        logger.info("OpenAI 클라이언트 초기화 완료")
    except Exception as e:
        logger.error(f"OpenAI 클라이언트 초기화 실패: {e}")
        raise

    try:
        init_db()
        logger.info("데이터베이스 초기화 완료")
    except Exception as e:
        logger.error(f"데이터베이스 초기화 실패: {e}")
        raise

    try:
        build_store_if_missing(
            store_dir=CFG.store_dir,
            chunks_path=CFG.chunks_path,
            embed_model=CFG.embed_model,
        )
        logger.info("인덱스 스토어 준비 완료")
    except Exception as e:
        logger.error(f"인덱스 스토어 빌드 실패: {e}")
        raise

    try:
        init_retriever(
            RetrieverConfig(
                store_dir=CFG.store_dir,
                embed_model=CFG.embed_model,
                bm25_k=CFG.bm25_k,
                emb_k=CFG.emb_k,
                out_n=CFG.out_n,
            )
        )
        logger.info("Retriever 초기화 완료")
    except Exception as e:
        logger.error(f"Retriever 초기화 실패: {e}")
        raise

    logger.info("서버 시작 완료")


@app.post("/start", response_model=StartResponse)
def start_chat() -> StartResponse:
    """새 대화 세션 시작"""
    try:
        session_id = create_session()
        add_message(session_id=session_id, turn=0, role="assistant", content=GREETING_MESSAGE)
        logger.info(f"새 세션 시작: {session_id}")
        return StartResponse(session_id=session_id, greeting=GREETING_MESSAGE)
    except Exception as e:
        logger.error(f"세션 시작 실패: {e}")
        raise HTTPException(status_code=500, detail="세션 시작에 실패했습니다")


def extract_name_from_message(message: str) -> Optional[str]:
    """학생 메시지에서 이름 추출"""
    patterns = [
        r"(?:나는|저는|내\s*이름은?|제\s*이름은?)\s*([가-힣]{2,3})(?:이다|야|이야|예요|에요|입니다|이에요|인데|이고|이요)",
        r"(?:나는|저는|내\s*이름은?|제\s*이름은?)\s*([가-힣]{2,4})(?:\s*$|[.!?])",
        r"^([가-힣]{2,3})(?:이다|야|이야|예요|에요|입니다|이에요|요)?[.!]?$",
        r"([가-힣]{2,3})(?:라고\s*해|이라고\s*해)",
    ]
    exclude = {"안녕", "네가", "나도", "우리", "여기", "거기", "오늘", "내일", "어제", "그냥", "진짜", "너무"}

    for pat in patterns:
        m = re.search(pat, message.strip())
        if m and m.group(1) not in exclude:
            return m.group(1)
    return None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """대화 처리 - MCP Tool 기반 라우팅"""
    session = get_session(req.session_id)
    if not session:
        logger.warning(f"세션 없음: {req.session_id}")
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")
    if not session.is_active:
        logger.warning(f"종료된 세션 접근: {req.session_id}")
        raise HTTPException(status_code=400, detail="종료된 세션입니다")

    msg = (req.message or "").strip()
    logger.info(f"[{req.session_id}] 메시지 수신: {msg[:50]}...")
    turn = get_current_turn(req.session_id)

    # 이름 추출
    student_name = session.student_name
    if not student_name and turn <= 3:
        extracted = extract_name_from_message(msg)
        if extracted:
            student_name = extracted
            update_student_name(req.session_id, extracted)

    display_name = student_name or DEFAULT_STUDENT_NAME

    # 대화 히스토리 조회
    history = get_messages(req.session_id, limit=10)
    history_for_llm = [{"role": m.role, "content": m.content} for m in history]

    # 메시지 저장
    add_message(session_id=req.session_id, turn=turn, role="student", content=msg)

    # [MCP Tool] 의도 라우팅 - RAG 사용 여부 결정
    routing_decision = smart_route(OPENAI_CLIENT, msg, model=CFG.student_model)

    tool_decision = {
        "use_rag": routing_decision.use_rag,
        "reason": routing_decision.reason,
        "crisis_keywords": routing_decision.crisis_keywords,
    }

    if routing_decision.use_rag:
        # 위기 신호 감지 → RAG 파이프라인 실행
        cands = retrieve_candidates(msg)
        best = rerank_with_openai(
            client=OPENAI_CLIENT,
            query=msg,
            candidates=cands,
            model=CFG.rerank_model,
            excerpt_chars=1200,
        )
        best = validate_or_fallback(best, cands)

        answer = make_student_reply(
            msg,
            model=CFG.student_model,
            student_name=display_name,
            history=history_for_llm,
        )
        risk_out = analyze_risk(msg, selected_evidence=best, model=CFG.risk_model)

        add_message(
            session_id=req.session_id,
            turn=turn,
            role="assistant",
            content=answer,
            risk_score=risk_out["risk"].get("risk_score"),
            risk_level=risk_out["risk"].get("risk_level"),
        )

        # 사용자 종료 요청 체크
        session_ended = False
        end_reason = None
        teacher_report = None
        current_risk_level = risk_out["risk"].get("risk_level", "low")

        end_decision = decide_session_end(msg)
        if end_decision.should_end:
            session_ended = True
            end_reason = end_decision.end_reason
            end_session(req.session_id)

            # 교사 보고서 생성
            all_history = get_messages(req.session_id, limit=100)
            history_for_report = [{"role": m.role, "content": m.content} for m in all_history]
            full_risk_trend = get_risk_trend(req.session_id, last_n=50)
            max_risk = max(full_risk_trend) if full_risk_trend else risk_out["risk"].get("risk_score", 0)

            report = generate_teacher_report(
                client=OPENAI_CLIENT,
                session_id=req.session_id,
                student_name=student_name,
                history=history_for_report,
                risk_trend=full_risk_trend,
                max_risk_score=max_risk,
                max_risk_level=current_risk_level,
                end_reason=end_reason,
                model=CFG.student_model,
            )
            teacher_report = report.model_dump()

        return ChatResponse(
            session_id=req.session_id,
            turn=turn,
            student_name=display_name,
            answer_to_student=answer,
            rag_used=True,
            tool_decision=tool_decision,
            rag={
                "selected_evidence": best,
                "candidates": [
                    {"chunk_id": c["chunk_id"], "pages": c["pages"], "type": c["type"], "section": c["section"]}
                    for c in cands[:2]
                ],
            },
            risk=risk_out["risk"],
            routing=risk_out["routing"],
            session_ended=session_ended,
            end_reason=end_reason,
            teacher_report=teacher_report,
        )

    else:
        # 일반 대화 → RAG 없이 직접 응답
        session_ended = False
        end_reason = None
        teacher_report = None

        # 종료 조건 체크 (MCP Tool 감지 + 규칙 기반)
        end_decision = decide_session_end(msg)

        if routing_decision.end_requested or end_decision.should_end:
            session_ended = True
            end_reason = "user_requested"
            answer = end_decision.farewell_message or "그래, 오늘 얘기 고마웠어! 힘들면 언제든 다시 찾아와. 잘 지내!"
        else:
            answer = make_student_reply(
                msg,
                model=CFG.student_model,
                student_name=display_name,
                history=history_for_llm,
            )

        add_message(
            session_id=req.session_id,
            turn=turn,
            role="assistant",
            content=answer,
            risk_score=None,
            risk_level=None,
        )

        # 세션 종료 시 교사 보고서 생성
        if session_ended:
            end_session(req.session_id)
            all_history = get_messages(req.session_id, limit=100)
            history_for_report = [{"role": m.role, "content": m.content} for m in all_history]
            full_risk_trend = get_risk_trend(req.session_id, last_n=50)
            max_risk = max(full_risk_trend) if full_risk_trend else 0

            report = generate_teacher_report(
                client=OPENAI_CLIENT,
                session_id=req.session_id,
                student_name=student_name,
                history=history_for_report,
                risk_trend=full_risk_trend,
                max_risk_score=max_risk,
                max_risk_level="low",
                end_reason=end_reason,
                model=CFG.student_model,
            )
            teacher_report = report.model_dump()

        return ChatResponse(
            session_id=req.session_id,
            turn=turn,
            student_name=display_name,
            answer_to_student=answer,
            rag_used=False,
            tool_decision=tool_decision,
            rag=None,
            risk=None,
            routing=None,
            session_ended=session_ended,
            end_reason=end_reason,
            teacher_report=teacher_report,
        )


@app.get("/session/{session_id}")
def get_session_info(session_id: str):
    """세션 정보 조회"""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")

    messages = get_messages(session_id, limit=50)
    risk_trend = get_risk_trend(session_id, last_n=10)

    return {
        "session_id": session.session_id,
        "student_name": session.student_name,
        "is_active": session.is_active,
        "created_at": session.created_at,
        "message_count": len(messages),
        "risk_trend": risk_trend,
        "messages": [
            {"turn": m.turn, "role": m.role, "content": m.content[:100] + "..." if len(m.content) > 100 else m.content}
            for m in messages
        ],
    }


@app.get("/session/{session_id}/report")
def get_teacher_report(session_id: str):
    """교사용 보고서 조회 (대화 내역 + 보고서)"""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")

    all_history = get_messages(session_id, limit=100)
    if not all_history:
        raise HTTPException(status_code=400, detail="대화 내역이 없습니다")

    history_for_report = [{"role": m.role, "content": m.content} for m in all_history]
    full_risk_trend = get_risk_trend(session_id, last_n=50)
    max_risk = max(full_risk_trend) if full_risk_trend else 0
    max_level = "low"
    if max_risk >= 75:
        max_level = "critical"
    elif max_risk >= 50:
        max_level = "high"
    elif max_risk >= 25:
        max_level = "mid"

    end_reason = "user_requested" if not session.is_active else "none"

    report = generate_teacher_report(
        client=OPENAI_CLIENT,
        session_id=session_id,
        student_name=session.student_name,
        history=history_for_report,
        risk_trend=full_risk_trend,
        max_risk_score=max_risk,
        max_risk_level=max_level,
        end_reason=end_reason,
        model=CFG.student_model,
    )

    return {
        "session_id": session_id,
        "student_name": session.student_name,
        "is_active": session.is_active,
        "created_at": session.created_at,
        "conversation": [
            {"turn": m.turn, "role": m.role, "content": m.content}
            for m in all_history
        ],
        "teacher_report": report.model_dump(),
    }


@app.post("/session/{session_id}/end")
def end_session_endpoint(session_id: str):
    """세션 수동 종료 및 교사 보고서 생성"""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다")

    if not session.is_active:
        raise HTTPException(status_code=400, detail="이미 종료된 세션입니다")

    end_session(session_id)

    all_history = get_messages(session_id, limit=100)
    history_for_report = [{"role": m.role, "content": m.content} for m in all_history]
    full_risk_trend = get_risk_trend(session_id, last_n=50)
    max_risk = max(full_risk_trend) if full_risk_trend else 0
    max_level = "low"
    if max_risk >= 75:
        max_level = "critical"
    elif max_risk >= 50:
        max_level = "high"
    elif max_risk >= 25:
        max_level = "mid"

    report = generate_teacher_report(
        client=OPENAI_CLIENT,
        session_id=session_id,
        student_name=session.student_name,
        history=history_for_report,
        risk_trend=full_risk_trend,
        max_risk_score=max_risk,
        max_risk_level=max_level,
        end_reason="user_requested",
        model=CFG.student_model,
    )

    return {
        "status": "ended",
        "session_id": session_id,
        "teacher_report": report.model_dump(),
    }
