from __future__ import annotations

import json
from typing import List, Dict, Optional

from openai import OpenAI

from app.core.logger import get_logger
from app.core.schemas import TeacherReport, EndReason, RiskLevel

logger = get_logger("report_step")


def summarize_conversation(
    client: OpenAI,
    history: List[Dict[str, str]],
    model: str = "gpt-4o-mini",
) -> Dict[str, str]:
    """대화 내용을 요약하고 주요 우려사항 추출"""
    if not history:
        return {
            "summary": "대화 내용 없음",
            "concerns": [],
            "actions": [],
        }

    history_text = "\n".join(
        f"{'학생' if h.get('role') == 'student' else '챗봇'}: {h.get('content', '')[:300]}"
        for h in history[-20:]
    )

    system = """너는 학생 상담 대화를 분석하는 전문가야.
대화 내용을 보고 교사에게 전달할 보고서를 작성해.

출력 형식 (JSON):
{
    "summary": "대화 요약 (2-3문장)",
    "concerns": ["우려사항1", "우려사항2"],
    "actions": ["권장 조치1", "권장 조치2"]
}

주의:
- 객관적이고 전문적인 톤 유지
- 학생 개인정보 보호 고려
- 구체적이고 실행 가능한 조치 권장"""

    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "concerns": {"type": "array", "items": {"type": "string"}},
            "actions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "concerns", "actions"],
        "additionalProperties": False,
    }

    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"대화 내용:\n{history_text}"},
            ],
            max_output_tokens=500,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "report_summary",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        return json.loads(resp.output_text)
    except Exception as e:
        logger.error(f"대화 요약 생성 실패: {e}")
        return {
            "summary": "대화 요약 생성 실패",
            "concerns": [],
            "actions": ["수동 검토 필요"],
        }


def calculate_risk_summary(risk_trend: List[int], max_level: RiskLevel) -> str:
    """위험도 추이 요약"""
    if not risk_trend:
        return "위험도 데이터 없음"

    avg_score = sum(risk_trend) / len(risk_trend)
    max_score = max(risk_trend)

    if max_level == "critical":
        return f"위험: 최대 {max_score}점, 평균 {avg_score:.0f}점. 즉각적인 개입 필요."
    elif max_level == "high":
        return f"주의: 최대 {max_score}점, 평균 {avg_score:.0f}점. 면밀한 관찰 권장."
    elif max_level == "mid":
        return f"관심: 최대 {max_score}점, 평균 {avg_score:.0f}점. 지속적인 모니터링 필요."
    else:
        return f"안정: 최대 {max_score}점, 평균 {avg_score:.0f}점. 정상 범위."


def generate_teacher_report(
    client: OpenAI,
    session_id: str,
    student_name: Optional[str],
    history: List[Dict[str, str]],
    risk_trend: List[int],
    max_risk_score: int,
    max_risk_level: RiskLevel,
    end_reason: EndReason,
    session_duration: Optional[str] = None,
    model: str = "gpt-4o-mini",
) -> TeacherReport:
    """세션 종료 시 교사용 보고서 생성"""
    logger.info(f"교사 보고서 생성 시작: {session_id}")

    llm_summary = summarize_conversation(client, history, model)
    risk_summary = calculate_risk_summary(risk_trend, max_risk_level)

    logger.info(f"교사 보고서 생성 완료: {session_id}")
    return TeacherReport(
        session_id=session_id,
        student_name=student_name,
        total_turns=len([h for h in history if h.get("role") == "student"]),
        session_duration=session_duration,
        end_reason=end_reason,
        risk_summary=risk_summary,
        max_risk_score=max_risk_score,
        max_risk_level=max_risk_level,
        risk_trend=risk_trend,
        conversation_summary=llm_summary.get("summary", ""),
        key_concerns=llm_summary.get("concerns", []),
        recommended_actions=llm_summary.get("actions", []),
    )
