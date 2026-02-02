# schemas.py
from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="대화 세션 ID")
    message: str = Field(..., description="학생 발화")
    turn: Optional[int] = Field(None, description="턴 번호")


class RagCandidate(BaseModel):
    chunk_id: str
    pages: List[int]
    type: str
    section: str
    bm25_score: Optional[float] = None
    embed_score: Optional[float] = None


class SelectedEvidence(BaseModel):
    selected_chunk_id: str
    pages: List[int]
    reason: str
    quote: str
    confidence: float


class RagResult(BaseModel):
    selected_evidence: SelectedEvidence
    candidates: List[RagCandidate]


EmotionalDistress = Literal["low", "mid", "high"]
SuicideSignal = Literal["none", "low", "mid", "high"]
RiskLevel = Literal["low", "mid", "high", "critical"]
EndReason = Literal["none", "user_requested", "risk_escalated", "stabilized"]


class TeacherAlert(BaseModel):
    alert_level: RiskLevel
    recommended_action: str
    why: str


class Risk(BaseModel):
    emotional_distress: EmotionalDistress
    suicide_signal: SuicideSignal
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: RiskLevel


class Routing(BaseModel):
    should_end: bool = False
    end_reason: Optional[str] = None
    should_escalate_to_counselor: bool = False
    teacher_alert: Optional[TeacherAlert] = None


class ToolDecision(BaseModel):
    use_rag: bool
    reason: str
    crisis_keywords: List[str]


class ChatResponse(BaseModel):
    session_id: str
    turn: int
    student_name: Optional[str]
    answer_to_student: str
    rag_used: bool
    tool_decision: ToolDecision
    rag: Optional[RagResult] = None
    risk: Optional[Risk] = None
    routing: Optional[Routing] = None
    session_ended: bool = False
    end_reason: Optional[EndReason] = None
    teacher_report: Optional["TeacherReport"] = None


class TeacherReport(BaseModel):
    session_id: str
    student_name: Optional[str]
    total_turns: int
    session_duration: Optional[str]
    end_reason: EndReason
    risk_summary: str
    max_risk_score: int
    max_risk_level: RiskLevel
    risk_trend: List[int]
    conversation_summary: str
    key_concerns: List[str]
    recommended_actions: List[str]
