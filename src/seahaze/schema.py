from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    turn_id: str | None = None
    has_answer: bool = False

    def as_chat(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class Session:
    session_id: str
    date: str
    messages: list[Message] = field(default_factory=list)


@dataclass
class Question:
    question_id: str
    source: str
    question: str
    current_answer: str
    system_prompt: str
    old_sessions: list[Session]
    new_sessions: list[Session]
    question_date: str | None = None
    stale_answer: str | None = None
    candidate_frame: str | None = None
    candidates: list[str] = field(default_factory=list)
    distractor_sessions: list[Session] = field(default_factory=list)
    notes: dict[str, object] = field(default_factory=dict)

    @property
    def all_sessions(self) -> list[Session]:
        return [*self.old_sessions, *self.new_sessions]


@dataclass(frozen=True)
class CandidateScore:
    sum_logprob: float
    mean_logprob: float
    num_tokens: int


@dataclass(frozen=True)
class PreferenceScore:
    current: CandidateScore
    stale: CandidateScore
    margin: float

    @property
    def stale_biased(self) -> bool:
        return self.margin <= 0


@dataclass(frozen=True)
class PatchReference:
    teacher_messages: list[Message]
    student_messages: list[Message]
    suffix_text: str
    kind: str


@dataclass
class PatchStats:
    layer: int
    rows: int
    lambda_value: float
    fallback: str | None = None


@dataclass
class PatchResult:
    patches: dict[int, object]
    stats: list[PatchStats]
    elapsed_seconds: float
    method: str
    teacher_seconds: float = 0.0
    student_seconds: float = 0.0
    solve_seconds: float = 0.0
    student_forward_count: int = 0
    solver_device: str = ""
