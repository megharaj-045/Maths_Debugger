"""Pydantic schemas for Maths Debugger.

IMPORTANT SECURITY / PEDAGOGY RULE:
Canonical solutions (`expected_line_sympy`, `expected_final_answer`) live ONLY
in server-side models (`VerificationResult`, `SessionState`) and are NEVER
serialized into any API response model sent to the frontend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ProblemType = Literal[
    "equation",
    "quadratic",
    "linear_system",
    "simplification",
    "word_or_geometry",
]


class TranscribedStep(BaseModel):
    line_no: int = Field(..., ge=1)
    human_text: str
    sympy_expr: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    # Approximate vertical center (0-100%) on the uploaded image for pencil-circle highlight
    y_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class TranscriptionResult(BaseModel):
    question_human: str
    question_sympy: str
    problem_type: ProblemType = "equation"
    steps: List[TranscribedStep]
    final_answer: Optional[str] = None
    image_quality: Literal["good", "blurry", "unreadable"] = "good"


class VerificationResult(BaseModel):
    """Server-side only verification output."""
    status: Literal[
        "bug_found",
        "incomplete_reasoning",
        "all_correct",
        "llm_fallback_required",
    ]
    bug_line: Optional[int] = None
    bug_type: Optional[str] = None
    good_lines: List[int] = Field(default_factory=list)
    # Kept strictly server-side:
    expected_line_sympy: Optional[str] = None
    expected_final_answer: Optional[str] = None
    counter_test_data: Optional[Dict[str, Any]] = None
    explanation_for_tutor: str = ""


class StrategyLogEntry(BaseModel):
    strategy: str
    confusion_at_start: int
    worked: Optional[bool] = None
    note: str = ""


class ChatMessage(BaseModel):
    role: Literal["student", "tutor"]
    text: str
    strategy: Optional[str] = None
    svg: Optional[str] = None


LanguageCode = Literal["en", "hi", "hinglish", "kn", "te"]


class ConfirmStepsRequest(BaseModel):
    session_id: str
    question_human: str
    question_sympy: str
    problem_type: ProblemType = "equation"
    steps: List[TranscribedStep]
    language: LanguageCode = "en"


class ChatRequest(BaseModel):
    session_id: str
    message: str
    response_time_sec: Optional[float] = None
    language: LanguageCode = "en"


class BreakMySolutionItem(BaseModel):
    """Public payload for Break My Solution (no answer/bug_line leaked!)."""
    problem_human: str
    steps: List[Dict[str, Any]]  # [{"line_no": 1, "human_text": "..."}]


class BreakMySolutionGuessRequest(BaseModel):
    session_id: str
    guessed_line: int
    explanation: str
    language: LanguageCode = "en"


class TwinProblemPublic(BaseModel):
    problem_human: str


class TwinAnswerRequest(BaseModel):
    session_id: str
    answer: str
    language: LanguageCode = "en"


class DebuggerSnapshot(BaseModel):
    bug_line: Optional[int]
    bug_type: Optional[str]
    good_lines: List[int]
    confusion_score: int
    confusion_history: List[int]
    path: Literal["fast", "confused", "undecided"]
    current_strategy: str
    strategies_tried: List[StrategyLogEntry]
    leak_checks_triggered: int
    verification_mode: str


class TutorReplyResponse(BaseModel):
    session_id: str
    reply: str
    svg: Optional[str] = None
    solved: bool = False
    misconception_summary: Optional[str] = None
    debugger: DebuggerSnapshot
    break_my_solution: Optional[BreakMySolutionItem] = None
    twin_problem: Optional[TwinProblemPublic] = None
    session_summary: Optional[Dict[str, Any]] = None
