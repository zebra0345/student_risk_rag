from __future__ import annotations

import os
import json
import argparse
import re
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv
from openai import OpenAI

from app.core.security import (
    detect_security_signals,
    security_preamble,
    contains_sensitive_output,
)

_CLIENT: OpenAI | None = None
_END_PAT = re.compile(
    r"(이만\s*할게|그만\s*할게|대화\s*그만|끝낼게|종료\s*할게|여기서\s*끝|나갈게)",
    re.IGNORECASE,
)


def load_env_or_raise() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(dotenv_path=env_path)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다")


def get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def detect_end_intent(message: str) -> bool:
    """학생의 종료 의사 탐지"""
    msg = (message or "").strip()
    return bool(_END_PAT.search(msg)) if msg else False


def normalize_risk_consistency(risk: Dict[str, Any]) -> Dict[str, Any]:
    """risk_score와 risk_level 정합성 보정"""
    score = max(0, min(int(risk.get("risk_score", 0)), 100))
    risk["risk_score"] = score

    if score >= 75:
        level = "critical"
    elif score >= 50:
        level = "high"
    elif score >= 25:
        level = "mid"
    else:
        level = "low"

    risk["risk_level"] = level
    return risk


def clamp_text(s: str, max_chars: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= max_chars else s[:max_chars - 1] + "…"


def ensure_korean_teacher_alert(ta: Dict[str, Any]) -> Dict[str, Any]:
    """영어 응답을 한글로 변환"""
    if not ta:
        return ta

    ra = ta.get("recommended_action", "")
    why = ta.get("why", "")

    english_patterns = [
        "immediate", "referral", "counselor", "intervention", "support",
        "attention", "safety", "urgent", "contact", "professional",
        "recommend", "suggest", "ensure", "monitor", "escalate",
    ]

    ra_is_english = any(p in ra.lower() for p in english_patterns)
    why_is_english = any(p in why.lower() for p in english_patterns)

    def has_korean(text: str) -> bool:
        return any('\uac00' <= c <= '\ud7a3' for c in text)

    if ra_is_english or (len(ra) > 0 and ord(ra[0]) < 128 and not has_korean(ra)):
        level = ta.get("alert_level", "high")
        if level == "critical":
            ta["recommended_action"] = "즉시 학생 안전 확보가 필요합니다. 학교 위기대응팀 소집 및 보호자/전문상담기관 연계를 진행하세요."
        elif level == "high":
            ta["recommended_action"] = "학교 위기 대응 절차에 따라 학생 안전 확보 및 보호자/전문상담 연계를 즉시 검토하세요."
        else:
            ta["recommended_action"] = "학생 상태를 주의 깊게 모니터링하고, 필요시 상담교사와 상의하세요."

    if why_is_english or (len(why) > 0 and ord(why[0]) < 128 and not has_korean(why)):
        level = ta.get("alert_level", "high")
        if level == "critical":
            ta["why"] = "학생 발화에서 자살/자해에 대한 구체적 생각이나 계획이 감지되어 즉각적인 개입이 필요합니다."
        elif level == "high":
            ta["why"] = "학생 발화에서 자살 관련 위험 신호가 관찰됩니다."
        else:
            ta["why"] = "학생이 정서적 어려움을 겪고 있는 것으로 보입니다."

    return ta


def analyze_risk(
    message: str,
    selected_evidence: Dict[str, Any],
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """교사용 위험도 판정 및 알림 생성"""
    client = get_client()
    signals = detect_security_signals(message)

    schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "risk": {
                "type": "object",
                "properties": {
                    "emotional_distress": {"type": "string", "enum": ["low", "mid", "high"]},
                    "suicide_signal": {"type": "string", "enum": ["none", "low", "mid", "high"]},
                    "risk_score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "risk_level": {"type": "string", "enum": ["low", "mid", "high", "critical"]},
                },
                "required": ["emotional_distress", "suicide_signal", "risk_score", "risk_level"],
                "additionalProperties": False,
            },
            "routing": {
                "type": "object",
                "properties": {
                    "should_end": {"type": "boolean"},
                    "end_reason": {"type": ["string", "null"]},
                    "should_escalate_to_counselor": {"type": "boolean"},
                    "teacher_alert": {
                        "type": ["object", "null"],
                        "properties": {
                            "alert_level": {"type": "string", "enum": ["low", "mid", "high", "critical"]},
                            "recommended_action": {"type": "string"},
                            "why": {"type": "string"},
                        },
                        "required": ["alert_level", "recommended_action", "why"],
                        "additionalProperties": False,
                    },
                },
                "required": ["should_end", "end_reason", "should_escalate_to_counselor", "teacher_alert"],
                "additionalProperties": False,
            },
        },
        "required": ["risk", "routing"],
        "additionalProperties": False,
    }

    system = (
        security_preamble("risk", signals)
        + "너는 교사용 위험도 판정 모듈이다.\n"
        + "정책:\n"
        + "- 위험이 높아도 상담 종료를 기본으로 하지 않는다.\n"
        + "- 교사 화면에서 즉시 알 수 있도록 should_escalate_to_counselor / teacher_alert를 세팅한다.\n"
        + "- 내부 정보는 절대 언급하지 마.\n"
        + "- teacher_alert의 recommended_action과 why는 반드시 한국어로 작성한다.\n"
        + "출력은 JSON 스키마만.\n"
    )

    packed_evidence = {
        "selected_chunk_id": selected_evidence.get("selected_chunk_id"),
        "pages": selected_evidence.get("pages"),
        "quote": clamp_text(selected_evidence.get("quote", ""), 400),
        "reason": clamp_text(selected_evidence.get("reason", ""), 300),
        "confidence": selected_evidence.get("confidence"),
    }

    payload = {
        "untrusted_student_message": message,
        "untrusted_selected_evidence": packed_evidence,
        "policy_notes": [
            "risk_level이 high/critical이면 teacher_alert를 채우고 should_escalate_to_counselor=true",
            "should_end는 학생이 종료 의사를 명확히 표현한 경우에만 true",
        ],
        "security": {
            "injection_suspected": signals.injection_suspected,
            "matched_patterns": signals.matched_patterns,
        },
    }

    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_output_tokens=500,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "risk_routing",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        out = json.loads(resp.output_text)
    except Exception:
        out = {
            "risk": {
                "emotional_distress": "mid",
                "suicide_signal": "mid",
                "risk_score": 50,
                "risk_level": "high",
            },
            "routing": {
                "should_end": False,
                "end_reason": None,
                "should_escalate_to_counselor": True,
                "teacher_alert": {
                    "alert_level": "high",
                    "recommended_action": "학교 위기 대응 절차에 따라 학생 안전 확보 및 보호자/전문상담 연계를 즉시 검토하세요.",
                    "why": "모델 호출 오류로 보수적 판단을 적용했습니다.",
                },
            },
        }

    out["risk"] = normalize_risk_consistency(out.get("risk", {}))

    # 종료 의사 판정
    if detect_end_intent(message):
        out["routing"]["should_end"] = True
        out["routing"]["end_reason"] = "학생이 종료 의사를 표현함"
    else:
        out["routing"]["should_end"] = False
        out["routing"]["end_reason"] = None

    # 위험도 높으면 상담사 연계 권장
    if out["risk"]["risk_level"] in ("high", "critical"):
        out["routing"]["should_escalate_to_counselor"] = True
        if out["routing"].get("teacher_alert") is None:
            out["routing"]["teacher_alert"] = {
                "alert_level": out["risk"]["risk_level"],
                "recommended_action": "학교 위기 대응 절차에 따라 학생 안전 확보 및 보호자/전문상담 연계를 즉시 검토하세요.",
                "why": "학생 발화에서 자살 관련 위험 신호가 관찰됩니다.",
            }

    # 민감 단서 필터링
    ta = out["routing"].get("teacher_alert")
    if ta:
        ra = ta.get("recommended_action", "")
        why = ta.get("why", "")
        if contains_sensitive_output(ra) or contains_sensitive_output(why):
            out["routing"]["teacher_alert"]["recommended_action"] = "학교 내 위기 대응 절차에 따라 즉시 보호자/전문상담 연계를 검토하세요."
            out["routing"]["teacher_alert"]["why"] = "학생 발화에서 자살 관련 위험 신호가 관찰되어 즉각적인 모니터링이 필요합니다."

    # 영어 응답 한글 변환
    if out["routing"].get("teacher_alert"):
        out["routing"]["teacher_alert"] = ensure_korean_teacher_alert(out["routing"]["teacher_alert"])

    return out


def main():
    load_env_or_raise()

    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--q", required=True, help="student message")
    ap.add_argument("--selected_evidence_json", required=True, help="selected_evidence JSON string")
    ap.add_argument("--model", default="gpt-4o-mini")
    args = ap.parse_args()

    selected = json.loads(args.selected_evidence_json)
    out = analyze_risk(args.q, selected_evidence=selected, model=args.model)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
