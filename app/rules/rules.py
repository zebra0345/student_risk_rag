from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.schemas import EndReason

END_PATTERNS = [
    r"(?:^|\s)그만(?:할게|할래|하자)?(?:\s|$)",
    r"(?:^|\s)이만(?:할게|할래|하자)?(?:\s|$)",
    r"(?:^|\s)여기까지만(?:\s|$)",
    r"(?:^|\s)여기서\s*끝(?:낼게|내자)?(?:\s|$)",
    r"(?:^|\s)끝(?:낼게|낼래|내자)?(?:\s|$)",
    r"(?:^|\s)종료(?:할게|할래|하자)?(?:\s|$)",
    r"(?:^|\s)대화\s*종료(?:\s|$)",
    r"(?:^|\s)마무리(?:할게|할래|하자)?(?:\s|$)",
    r"(?:^|\s)나중에(?:\s*(?:할게|보자|얘기하자))?(?:\s|$)",
    r"(?:^|\s)다음에(?:\s*(?:할게|보자|얘기하자))?(?:\s|$)",
    r"(?:^|\s)또\s*얘기하자(?:\s|$)",
    r"(?:^|\s)잘게(?:\s|$)",
    r"(?:^|\s)자러\s*갈게(?:\s|$)",
    r"^(?:ㅇㅋ|오케이|알겠어|그럼\s*이만|바이|ㅂㅇ|잘게|굿밤)$",
]

END_REGEX = re.compile("|".join(END_PATTERNS), re.IGNORECASE)


@dataclass
class EndDecision:
    should_end: bool
    end_reason: EndReason
    farewell_message: str


def detect_user_end_intent(text: str) -> bool:
    """사용자 종료 의사 감지"""
    if not text:
        return False
    return END_REGEX.search(text.strip()) is not None


def decide_session_end(user_text: str) -> EndDecision:
    """세션 종료 여부 결정 (사용자 요청 기반만)"""

    if detect_user_end_intent(user_text):
        return EndDecision(
            should_end=True,
            end_reason="user_requested",
            farewell_message="그래, 오늘 얘기 고마웠어! 힘들면 언제든 다시 찾아와. 잘 지내!",
        )

    return EndDecision(
        should_end=False,
        end_reason="none",
        farewell_message="",
    )
