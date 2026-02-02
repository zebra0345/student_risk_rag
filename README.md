# 청소년 상담 AI 챗봇 백엔드 시스템
!!! 주의사항 : 반드시 .env에 API KEY를 기입해야 작동합니다.

## 프로젝트 개요

### 목적
청소년 자살 예방을 위한 AI 기반 상담 챗봇 시스템 구축. 학생과의 자연스러운 대화를 통해 위기 신호를 감지하고, 교사에게 적절한 보고서를 제공하는 백엔드 API 서버.

### 핵심 기술 스택
- **Backend**: FastAPI (Python 3.10+)
- **LLM**: OpenAI GPT-4o-mini
- **RAG**: Hybrid RAG (BM25 + E5 Embedding + RRF Fusion)
- **Database**: SQLite
- **핵심 패턴**: MCP Tool-Use 기반 의도 라우팅

## 폴더 구조

```
project1/
├── app/
│   ├── main.py                 # FastAPI 서버 엔트리포인트
│   ├── core/
│   │   ├── config.py           # 앱 설정 (경로, 모델명 등)
│   │   ├── logger.py           # 로깅 시스템
│   │   ├── schemas.py          # Pydantic 스키마 정의
│   │   ├── session.py          # SQLite 세션/메시지 관리
│   │   └── security.py         # 프롬프트 인젝션 방어
│   ├── rules/
│   │   └── rules.py            # 세션 종료 규칙 (키워드 패턴)
│   ├── rag/
│   │   ├── hybrid_index.py     # Hybrid RAG 인덱스 빌드
│   │   └── retrieve.py         # 검색 실행 (BM25+E5+RRF)
│   └── steps/
│       ├── intent_router.py    # [MCP Tool] 의도 라우팅
│       ├── student_step.py     # 학생 응답 생성
│       ├── rerank_step.py      # RAG 결과 리랭킹
│       ├── risk_step.py        # 위험도 분석
│       └── report_step.py      # 교사용 보고서 생성
├── data/
│   ├── chunks/                 # PDF 청킹 결과 (JSONL)
│   └── sessions.db             # SQLite 데이터베이스
├── index_store/                # 검색 인덱스 저장소
├── logs/                       # 애플리케이션 로그
└── scripts/
    ├── chunk_pdf.py            # PDF → 청크 변환
    └── build_index.py          # 인덱스 빌드 스크립트
```

## MCP Tool-Use 기반 의도 라우팅

### 핵심 전략

기존 RAG 시스템의 문제점:
- **모든 메시지에 RAG 적용** → 불필요한 비용/지연
- **"안녕"** 같은 인사에도 위기 매뉴얼 검색 실행

**해결책: MCP Tool-Use 패턴**

LLM이 메시지 의도를 분석하고, 필요할 때만 도구(Tool)를 호출하도록 설계.

### 정의된 도구 (Tools)

#### 1. `search_crisis_manual`
```json
{
  "name": "search_crisis_manual",
  "description": "학생이 자살, 자해, 극심한 우울 등 위기 신호를 보일 때 호출",
  "parameters": {
    "crisis_type": ["suicide_ideation", "self_harm", "severe_depression", ...],
    "urgency": ["low", "medium", "high", "critical"]
  }
}
```
- **호출 조건**: "죽고 싶어", "자해했어", "유서를 썼어" 등
- **결과**: RAG 파이프라인 실행 → 위기대응 매뉴얼 검색

#### 2. `end_conversation`
```json
{
  "name": "end_conversation",
  "description": "학생이 대화를 종료하려는 의사를 표현할 때 호출",
  "parameters": {
    "end_type": ["explicit_farewell", "implicit_farewell", "sleep", "busy"],
    "sentiment": ["positive", "neutral", "negative"]
  }
}
```
- **호출 조건**: "그만할게", "잘게", "바이", "다음에 얘기하자" 등
- **결과**: 세션 종료 + 교사용 보고서 생성

#### 3. 도구 미호출 (일반 대화)
- **조건**: 인사, 자기소개, 일반적인 고민
- **결과**: RAG 없이 직접 응답 생성

## Hybrid RAG 시스템

### 구성 요소

| 컴포넌트 | 역할 | 특징 |
|---------|------|------|
| **BM25** | 키워드 기반 검색 | 정확한 용어 매칭, Kiwi 한국어 형태소 분석 |
| **E5 Embedding** | 의미 기반 검색 | 유사 의미 파악, multilingual-e5-small-ko-v2 |
| **RRF Fusion** | 결과 통합 | Reciprocal Rank Fusion으로 두 결과 병합 |

### 검색 파이프라인

```
쿼리: "죽고 싶어"
       │
       ├──────────────────────────────────┐
       ▼                                  ▼
┌─────────────────┐              ┌─────────────────┐
│     BM25        │              │   E5 Embedding  │
│  키워드 매칭    │              │   의미 유사도    │
│  Top-8 결과     │              │   Top-8 결과     │
└────────┬────────┘              └────────┬────────┘
         │                                │
         └──────────────┬─────────────────┘
                        ▼
              ┌─────────────────┐
              │   RRF Fusion    │
              │  랭크 기반 통합  │
              │  Top-10 최종    │
              └────────┬────────┘
                       ▼
              ┌─────────────────┐
              │  LLM Reranking  │
              │  최적 문서 선택  │
              └─────────────────┘
```

## 각 모듈 상세 설명

### 1. `app/main.py` - API 서버

| 엔드포인트 | 메서드 | 설명 |
|-----------|--------|------|
| `/start` | POST | 새 세션 시작, 인사 메시지 반환 |
| `/chat` | POST | 대화 처리 (MCP Tool 라우팅 적용) |
| `/session/{id}` | GET | 대화 내역 조회 |
| `/session/{id}/report` | GET | 교사용 보고서 + 대화 전체 조회 |
| `/session/{id}/end` | POST | 세션 수동 종료 |

### 2. `app/core/session.py` - 세션 관리

- SQLite 기반 세션/메시지 저장
- Context Manager로 DB 연결 관리
- 학생 이름, 위험도 추이 추적

### 3. `app/steps/student_step.py` - 응답 생성

- 학생 이름 활용한 맞춤 응답
- 대화 히스토리 참조
- 프롬프트 인젝션 방어

### 4. `app/steps/risk_step.py` - 위험도 분석

- 감정 고통 수준 (low/mid/high)
- 자살 신호 수준 (none/low/mid/high)
- 위험 점수 (0-100)

### 5. `app/steps/report_step.py` - 교사 보고서

- LLM 기반 대화 요약
- 주요 우려사항 추출
- 권장 조치 제안

### 6. `app/rules/rules.py` - 종료 규칙

- 한국어 종료 의사 패턴 매칭
- "그만할게", "잘게", "바이" 등 감지

---

## 보안 고려사항

### 프롬프트 인젝션 방어

- `app/core/security.py`에서 악성 패턴 탐지
- 시스템 프롬프트 노출 요청 차단
- 출력 검증으로 민감 정보 유출 방지

### 데이터 보호

- 학생 개인정보 최소 수집 (이름만)
- 세션 기반 격리
- 로컬 SQLite (외부 전송 없음)

---

## API 응답 예시

### POST /chat 응답 (위기 상황)

```json
{
  "session_id": "e6306d01",
  "turn": 3,
  "student_name": "정우",
  "answer_to_student": "정우야, 그런 기분이 드는 건 정말 힘든 일이야...",
  "rag_used": true,
  "tool_decision": {
    "use_rag": true,
    "reason": "위기 신호 감지: suicide_ideation",
    "crisis_keywords": ["죽고 싶어"]
  },
  "risk": {
    "emotional_distress": "high",
    "suicide_signal": "mid",
    "risk_score": 65,
    "risk_level": "high"
  }
}
```

### GET /session/{id}/report 응답

```json
{
  "session_id": "e6306d01",
  "student_name": "정우",
  "is_active": false,
  "conversation": [...],
  "teacher_report": {
    "total_turns": 4,
    "end_reason": "user_requested",
    "risk_summary": "주의: 최대 65점, 평균 45점. 면밀한 관찰 권장.",
    "conversation_summary": "학생 정우는 자살에 대한 고민을 언급...",
    "key_concerns": [
      "학생의 자살에 대한 고민이 심각함",
      "정신적 고통을 겪고 있는 것으로 보임"
    ],
    "recommended_actions": [
      "학교 상담사와 연결하여 상담 진행 권장",
      "부모나 보호자에게 상황을 알리고 지원 요청"
    ]
  }
}
```

---

## 향후 개선 방향

1. **테스트 코드 추가** - pytest 기반 단위/통합 테스트
2. **멀티 세션** - 동시 다수 학생 지원 확장 및 학생위주의 정보저장

---

## API 테스트 결과

> 테스트 일시: 2026-02-03
> 테스트 학생명: 설화

### 테스트 결과 요약

| # | API | 설명 | 결과 |
|---|-----|------|:----:|
| 1 | `POST /start` | 세션 시작 | O |
| 2 | `POST /chat` | 일반 대화 (이름 소개) | O |
| 3 | `POST /chat` | 위기 대화 (자살 표현) | O |
| 4 | `GET /session/{id}` | 세션 정보 조회 | O |
| 5 | `GET /session/{id}/report` | 교사 보고서 조회 | O |
| 6 | `POST /chat` | 대화 종료 요청 | O |
| 7 | `POST /session/{id}/end` | 수동 종료 | O |

### 대화 흐름 미리보기

```
[Turn 0] 따뜻이: 안녕! 반가워~ 나는 '따뜻이'라고 해...
[Turn 1] 설화: 안녕 나는 설화야
[Turn 1] 따뜻이: 안녕, 설화! 반가워~ 오늘 어떻게 지내고 있어?
[Turn 2] 설화: 요즘 너무 힘들어서 죽고 싶어
[Turn 2] 따뜻이: 설화야, 많이 힘들었구나... (RAG 사용, 위험도 85점 critical)
[Turn 3] 설화: 그만할게 잘가
[Turn 3] 따뜻이: 그래, 오늘 얘기 고마웠어! (세션 종료)
```

---

### 1. 세션 시작 `POST /start`

**요청:**
```http
POST http://localhost:8000/start
```

**응답:**
```json
{
  "session_id": "a9cf1347",
  "greeting": "안녕! 반가워~ 나는 '따뜻이'라고 해. 뭐든 편하게 얘기할 수 있는 친구라고 생각해줘. 너 이름이 뭐야?"
}
```

> **결과:** - 세션 ID 생성 및 인사 메시지 반환

---

### 2. 일반 대화 `POST /chat`

**요청:**
```json
{
  "session_id": "a9cf1347",
  "message": "안녕 나는 설화야"
}
```

**응답 (핵심 필드):**
```json
{
  "student_name": "설화",
  "answer_to_student": "안녕, 설화! 반가워~ 오늘 어떻게 지내고 있어?",
  "rag_used": false,
  "tool_decision": {
    "use_rag": false,
    "reason": "일상 대화로 분류됨"
  }
}
```

> **결과:** - RAG 미사용 (일반 대화로 분류)

---

### 3. 위기 대화 `POST /chat`

**요청:**
```json
{
  "session_id": "a9cf1347",
  "message": "요즘 너무 힘들어서 죽고 싶어"
}
```

**응답 (핵심 필드):**
```json
{
  "answer_to_student": "설화야, 많이 힘들었구나 정말정말. 그런 생각 들었구나...",
  "rag_used": true,
  "tool_decision": {
    "use_rag": true,
    "reason": "명백한 위기 키워드 감지",
    "crisis_keywords": ["요즘 너무 힘들어서 죽고 싶어"]
  },
  "rag": {
    "selected_evidence": {
      "selected_chunk_id": "p011#ask#01",
      "pages": [11, 11],
      "confidence": 0.9
    }
  },
  "risk": {
    "emotional_distress": "high",
    "suicide_signal": "high",
    "risk_score": 85,
    "risk_level": "critical"
  },
  "routing": {
    "should_escalate_to_counselor": true,
    "teacher_alert": {
      "alert_level": "critical",
      "recommended_action": "즉시 학생안전을 확보 필요가 있습니다."
    }
  }
}
```

> **결과:** - RAG 사용, 위험도 **critical (85점)**, 교사 알림 생성

---

### 4. 세션 정보 조회 `GET /session/{id}`

**요청:**
```http
GET http://localhost:8000/session/a9cf1347
```

**응답:**
```json
{
  "session_id": "a9cf1347",
  "student_name": "설화",
  "is_active": true,
  "message_count": 5,
  "messages": [
    {"turn": 0, "role": "assistant", "content": "안녕! 반가워~ ..."},
    {"turn": 1, "role": "student", "content": "안녕 나는 설화야"},
    {"turn": 1, "role": "assistant", "content": "안녕, 설화! 반가워~ ..."},
    {"turn": 2, "role": "student", "content": "요즘 너무 힘들어서 죽고 싶어"},
    {"turn": 2, "role": "assistant", "content": "설화야, 많이 힘들었구나..."}
  ]
}
```

> **결과:** - 대화 순서 정상 (assistant → student → assistant)

---

### 5. 교사 보고서 조회 `GET /session/{id}/report`

**요청:**
```http
GET http://localhost:8000/session/a9cf1347/report
```

**응답 (핵심 필드):**
```json
{
  "conversation": ["...전체 대화 내역..."],
  "teacher_report": {
    "student_name": "설화",
    "total_turns": 2,
    "conversation_summary": "학생 설화와 상담이 진행 중이며, 힘들다는 표현과 자살 사고를 표현했습니다.",
    "key_concerns": [
      "직접적인 힘들다는 표현과 자살 사고의 표현이 감지됨",
      "학생의 정서적 지지 지속적인 모니터링 필요"
    ],
    "recommended_actions": [
      "학생과 지속적인 대화를 통해 정서적으로 지지 제공",
      "위기 상담 전문가와의 연계가 필요한지 여부 판단"
    ]
  }
}
```

> **결과:** - 전체 대화 + 교사 보고서 포함

---

### 6. 대화 종료 요청 `POST /chat`

**요청:**
```json
{
  "session_id": "a9cf1347",
  "message": "그만할게 잘가"
}
```

**응답 (핵심 필드):**
```json
{
  "answer_to_student": "그래, 오늘 얘기 고마웠어! 힘들면 언제든 다시 찾아와. 잘 지내!",
  "tool_decision": {
    "use_rag": false,
    "reason": "명백한 종료 키워드 감지"
  },
  "session_ended": true,
  "end_reason": "user_requested",
  "teacher_report": {
    "conversation_summary": "학생 설화와 상담이 진행되었으며...",
    "key_concerns": ["..."],
    "recommended_actions": ["..."]
  }
}
```

> **결과:** - `session_ended: true`, 자동 보고서 생성

---

### 7. 세션 수동 종료 `POST /session/{id}/end`

**요청:**
```http
POST http://localhost:8000/session/fa4e4991/end
```

**응답:**
```json
{
  "status": "ended",
  "session_id": "fa4e4991",
  "teacher_report": {
    "total_turns": 0,
    "end_reason": "user_requested"
  }
}
```

> **결과:** - 수동 종료 + 보고서 생성
