from __future__ import annotations

import json
from dataclasses import dataclass

from openai import OpenAI

from app.core.logger import get_logger

logger = get_logger("intent_router")


@dataclass
class RoutingDecision:
    use_rag: bool
    reason: str
    crisis_keywords: list[str]
    end_requested: bool = False
    end_type: str = ""
    end_sentiment: str = ""


CRISIS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_crisis_manual",
        "description": (
            "학생이 자살, 자해, 극심한 우울, 죽고 싶다는 표현 등 위기 신호를 보일 때 "
            "교사용 위기대응 매뉴얼을 검색합니다. "
            "일상적인 대화(인사, 자기소개, 일반 고민)에는 사용하지 마세요."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "위기 상황 검색 쿼리"
                },
                "crisis_type": {
                    "type": "string",
                    "enum": ["suicide_ideation", "self_harm", "severe_depression", "crisis_signal", "other"],
                    "description": "위기 유형"
                },
                "urgency": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "긴급도"
                }
            },
            "required": ["query", "crisis_type", "urgency"]
        }
    }
}

END_CONVERSATION_TOOL = {
    "type": "function",
    "function": {
        "name": "end_conversation",
        "description": (
            "학생이 대화를 종료하려는 의사를 표현할 때 호출합니다. "
            "예: '그만할게', '이만 갈게', '잘게', '바이', '다음에 얘기하자' 등. "
            "단순히 주제를 바꾸거나 잠시 쉬는 것은 종료가 아닙니다."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "end_type": {
                    "type": "string",
                    "enum": ["explicit_farewell", "implicit_farewell", "sleep", "busy"],
                    "description": "종료 유형"
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "neutral", "negative"],
                    "description": "종료 시 감정 상태"
                }
            },
            "required": ["end_type", "sentiment"]
        }
    }
}

SYSTEM_PROMPT = """너는 학생 상담 메시지를 분석하는 라우터야.

학생 메시지를 보고:
1. 위기 신호(자살/자해/극심한 우울)가 있으면 → search_crisis_manual 도구 호출
2. 대화 종료 의사 표현이 있으면 → end_conversation 도구 호출
3. 일상 대화(인사, 자기소개, 일반 대화)면 → 도구 호출 없이 바로 응답

위기 신호 예시:
- "죽고 싶어", "사라지고 싶어", "살기 싫어"
- "자해했어", "손목을 그었어"
- "아무 의미 없어", "다 끝내고 싶어"
- "유서를 썼어", "방법을 찾아봤어"

대화 종료 예시:
- "그만할게", "이만 갈게", "잘게", "바이"
- "다음에 얘기하자", "나중에 할게"
- "자러 갈게", "이제 그만"

일상 대화 예시:
- "안녕", "내 이름은 OO이야"
- "학교가 싫어", "친구랑 싸웠어"
- "시험 망했어", "부모님이 잔소리해"
- "그냥 심심해", "뭐해?"

주의: 단순히 힘들다, 우울하다 정도는 일상 대화로 분류.
명확한 자살/자해 언급이 있을 때만 search_crisis_manual을 사용해.
명확한 종료 의사가 있을 때만 end_conversation을 사용해."""


def route_message(
    client: OpenAI,
    message: str,
    model: str = "gpt-4o-mini",
) -> RoutingDecision:
    """메시지를 분석하여 RAG 사용 여부 및 종료 의사 결정"""

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"학생 메시지: {message}"},
            ],
            tools=[CRISIS_TOOL, END_CONVERSATION_TOOL],
            tool_choice="auto",
            max_tokens=150,
        )

        choice = resp.choices[0]

        if choice.message.tool_calls:
            tool_call = choice.message.tool_calls[0]
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name == "search_crisis_manual":
                return RoutingDecision(
                    use_rag=True,
                    reason=f"위기 신호 감지: {args.get('crisis_type', 'unknown')}",
                    crisis_keywords=[args.get("query", message)],
                )
            elif func_name == "end_conversation":
                return RoutingDecision(
                    use_rag=False,
                    reason=f"종료 의사 감지: {args.get('end_type', 'unknown')}",
                    crisis_keywords=[],
                    end_requested=True,
                    end_type=args.get("end_type", "explicit_farewell"),
                    end_sentiment=args.get("sentiment", "neutral"),
                )

        return RoutingDecision(
            use_rag=False,
            reason="일상 대화로 분류됨",
            crisis_keywords=[],
        )

    except Exception as e:
        logger.error(f"라우팅 오류: {e}")
        return RoutingDecision(
            use_rag=True,
            reason=f"라우팅 오류로 안전 모드 적용: {str(e)[:50]}",
            crisis_keywords=[message],
        )


def has_obvious_crisis_keywords(message: str) -> bool:
    """명백한 위기 키워드 빠른 체크 (LLM 호출 전 프리필터)"""
    keywords = [
        "죽고 싶", "죽을", "죽어버리", "사라지고 싶",
        "자살", "자해", "손목", "약 먹",
        "유서", "마지막", "끝내고 싶", "살기 싫",
        "다 끝", "의미 없", "가치 없",
    ]
    msg_lower = message.lower().replace(" ", "")
    return any(kw.replace(" ", "") in msg_lower for kw in keywords)


def has_obvious_end_keywords(message: str) -> bool:
    """명백한 종료 키워드 빠른 체크 (LLM 호출 전 프리필터)"""
    keywords = [
        "그만할게", "그만할래", "이만할게", "이만할래",
        "잘게", "바이", "ㅂㅇ", "굿밤",
        "자러갈게", "다음에", "나중에",
        "여기까지", "종료할게", "끝낼게",
    ]
    msg_lower = message.lower().replace(" ", "")
    return any(kw.replace(" ", "") in msg_lower for kw in keywords)


def smart_route(
    client: OpenAI,
    message: str,
    model: str = "gpt-4o-mini",
) -> RoutingDecision:
    """스마트 라우팅: 키워드 프리필터 + LLM 판단"""

    # 1단계: 명백한 위기 키워드 있으면 바로 RAG
    if has_obvious_crisis_keywords(message):
        return RoutingDecision(
            use_rag=True,
            reason="명백한 위기 키워드 감지",
            crisis_keywords=[message],
        )

    # 2단계: 명백한 종료 키워드 있으면 바로 종료 처리
    if has_obvious_end_keywords(message):
        return RoutingDecision(
            use_rag=False,
            reason="명백한 종료 키워드 감지",
            crisis_keywords=[],
            end_requested=True,
            end_type="explicit_farewell",
            end_sentiment="neutral",
        )

    # 3단계: 애매한 경우 LLM 판단
    return route_message(client, message, model)
