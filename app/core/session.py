# app/core/session.py
"""
SQLite 기반 세션 관리 모듈
- 학생 이름 기반 세션
- 대화 히스토리 저장
- 위험도 추이 추적
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Generator

from dataclasses import dataclass

from app.core.logger import get_logger

logger = get_logger("session")

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "sessions.db"


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """SQLite 연결 컨텍스트 매니저"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    except sqlite3.Error as e:
        conn.rollback()
        logger.error(f"DB 오류: {e}")
        raise
    finally:
        conn.close()


def init_db() -> None:
    """테이블 생성 (서버 시작 시 1회)"""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                student_name TEXT,
                created_at TEXT,
                updated_at TEXT,
                is_active INTEGER DEFAULT 1
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                turn INTEGER,
                role TEXT,
                content TEXT,
                risk_score INTEGER,
                risk_level TEXT,
                created_at TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)

        conn.commit()
        logger.info("데이터베이스 테이블 초기화 완료")


@dataclass
class Session:
    session_id: str
    student_name: Optional[str]
    created_at: str
    updated_at: str
    is_active: bool


@dataclass
class Message:
    turn: int
    role: str  # "student" | "assistant"
    content: str
    risk_score: Optional[int] = None
    risk_level: Optional[str] = None


def create_session() -> str:
    """새 세션 생성, session_id 반환"""
    with get_connection() as conn:
        cursor = conn.cursor()
        session_id = str(uuid.uuid4())[:8]
        now = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO sessions (session_id, student_name, created_at, updated_at, is_active)
            VALUES (?, ?, ?, ?, 1)
        """, (session_id, None, now, now))

        conn.commit()
        logger.debug(f"세션 생성: {session_id}")
        return session_id


def update_student_name(session_id: str, name: str) -> None:
    """학생 이름 업데이트"""
    with get_connection() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        cursor.execute("""
            UPDATE sessions SET student_name = ?, updated_at = ? WHERE session_id = ?
        """, (name, now, session_id))

        conn.commit()
        logger.debug(f"학생 이름 업데이트: {session_id} -> {name}")


def get_session(session_id: str) -> Optional[Session]:
    """세션 조회"""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        row = cursor.fetchone()

        if not row:
            return None

        return Session(
            session_id=row["session_id"],
            student_name=row["student_name"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            is_active=bool(row["is_active"]),
        )


def add_message(
    session_id: str,
    turn: int,
    role: str,
    content: str,
    risk_score: Optional[int] = None,
    risk_level: Optional[str] = None,
) -> None:
    """메시지 저장"""
    with get_connection() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO messages (session_id, turn, role, content, risk_score, risk_level, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (session_id, turn, role, content, risk_score, risk_level, now))

        cursor.execute("""
            UPDATE sessions SET updated_at = ? WHERE session_id = ?
        """, (now, session_id))

        conn.commit()


def get_messages(session_id: str, limit: int = 20) -> List[Message]:
    """대화 히스토리 조회 (최근 N개, 삽입 순서 보장)"""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT turn, role, content, risk_score, risk_level
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
        """, (session_id,))

        rows = cursor.fetchall()

        messages = [
            Message(
                turn=row["turn"],
                role=row["role"],
                content=row["content"],
                risk_score=row["risk_score"],
                risk_level=row["risk_level"],
            )
            for row in rows
        ]

        return messages[-limit:] if len(messages) > limit else messages


def get_risk_trend(session_id: str, last_n: int = 5) -> List[int]:
    """최근 N개 위험도 점수 추이"""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT risk_score
            FROM messages
            WHERE session_id = ? AND role = 'student' AND risk_score IS NOT NULL
            ORDER BY turn DESC
            LIMIT ?
        """, (session_id, last_n))

        rows = cursor.fetchall()
        scores = [row["risk_score"] for row in rows if row["risk_score"] is not None]
        return list(reversed(scores))


def get_current_turn(session_id: str) -> int:
    """현재 턴 번호 조회"""
    with get_connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT MAX(turn) as max_turn FROM messages WHERE session_id = ?
        """, (session_id,))

        row = cursor.fetchone()
        return (row["max_turn"] or 0) + 1


def end_session(session_id: str) -> None:
    """세션 종료"""
    with get_connection() as conn:
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        cursor.execute("""
            UPDATE sessions SET is_active = 0, updated_at = ? WHERE session_id = ?
        """, (now, session_id))

        conn.commit()
        logger.info(f"세션 종료: {session_id}")
