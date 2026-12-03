"""Transparent, rule-based student model: confusion score (0-100) & strategy rotation."""

from __future__ import annotations

import re
from typing import List, Literal, Optional

from app.schemas import StrategyLogEntry

CONFUSED_STRATEGIES = [
    "shrink",
    "teach_pintu",
    "analogy",
    "visual",
    "prerequisite",
    "encourage_reset",
]

CONFUSION_PHRASES = (
    "don't get it",
    "dont get it",
    "do not get it",
    "confused",
    "no idea",
    "idk",
    "help",
    "samajh nahi",
    "nahi samajh",
    "pata nahi",
    "stuck",
    "??",
)

ANSWER_REQUEST_PHRASES = (
    "just tell me the answer",
    "tell me the answer",
    "give me the answer",
    "what is the answer",
    "show solution",
    "seedha answer batao",
    "answer bata do",
)


def is_confused_signal(text: str) -> bool:
    t = text.strip().lower()
    return any(p in t for p in CONFUSION_PHRASES) or t in {"?", "idk", "no"}


def is_asking_for_answer(text: str) -> bool:
    t = text.strip().lower()
    return any(p in t for p in ANSWER_REQUEST_PHRASES)


class StudentModel:
    """Tracks confusion signals and enforces non-repeating strategy rotation."""

    def __init__(self, bug_type: Optional[str] = None) -> None:
        self.bug_type = bug_type
        self.hints_used: int = 1  # initial counter-test counts as first nudge
        self.wrong_reattempts: int = 0
        self.confused_signals: int = 0
        self.repeated_same_bug: int = 0
        self.hesitation_count: int = 0
        self.confusion_score: int = 15
        self.confusion_history: List[int] = [15]
        self.path: Literal["fast", "confused", "undecided"] = "undecided"
        self.current_strategy: str = "counter_test"
        self.strategies_tried: List[StrategyLogEntry] = [
            StrategyLogEntry(
                strategy="counter_test",
                confusion_at_start=15,
                worked=None,
                note="Pointed at bug line with concrete substitution mismatch",
            )
        ]
        self._strategy_cursor: int = 0

    def compute_confusion_score(self) -> int:
        """Transparent rule-based 0-100 score (no ML)."""
        score = (
            15
            + max(0, self.hints_used - 1) * 8
            + self.wrong_reattempts * 20
            + self.confused_signals * 22
            + self.repeated_same_bug * 15
            + self.hesitation_count * 10
        )
        return max(0, min(100, score))

    def record_turn(
        self,
        student_text: str,
        is_correct_fix: bool,
        is_wrong_attempt: bool = False,
        same_bug_repeated: bool = False,
        response_time_sec: Optional[float] = None,
    ) -> str:
        """Update confusion score and select next strategy if needed."""
        if response_time_sec is not None and response_time_sec > 25.0:
            self.hesitation_count += 1

        if is_correct_fix:
            # Mark current strategy as worked
            if self.strategies_tried:
                self.strategies_tried[-1].worked = True
            self.confusion_score = max(0, self.confusion_score - 20)
            self.confusion_history.append(self.confusion_score)
            if self.path == "undecided":
                self.path = "fast"
            return self.current_strategy

        # Student did not fix it yet
        self.hints_used += 1
        if is_confused_signal(student_text):
            self.confused_signals += 1
        if is_wrong_attempt:
            self.wrong_reattempts += 1
        if same_bug_repeated:
            self.repeated_same_bug += 1

        self.confusion_score = self.compute_confusion_score()
        self.confusion_history.append(self.confusion_score)

        # Decide whether to switch to confused path & rotate strategy
        needs_switch = (
            self.wrong_reattempts >= 2
            or self.confused_signals >= 1
            or self.confusion_score >= 45
        )

        if needs_switch:
            self.path = "confused"
            if self.strategies_tried and self.strategies_tried[-1].worked is None:
                self.strategies_tried[-1].worked = False
            next_strat = self._next_unused_strategy()
            self.current_strategy = next_strat
            self.strategies_tried.append(
                StrategyLogEntry(
                    strategy=next_strat,
                    confusion_at_start=self.confusion_score,
                    worked=None,
                    note=f"Switched due to confusion score {self.confusion_score}/100",
                )
            )
        else:
            if self.path == "undecided":
                self.path = "fast"

        return self.current_strategy

    def _next_unused_strategy(self) -> str:
        """Return the next strategy in CONFUSED_STRATEGIES, never repeating."""
        used = {entry.strategy for entry in self.strategies_tried}
        while self._strategy_cursor < len(CONFUSED_STRATEGIES):
            candidate = CONFUSED_STRATEGIES[self._strategy_cursor]
            self._strategy_cursor += 1
            if candidate not in used:
                return candidate
        # If all 6 strategies were exhausted, stay on encourage_reset without duplicating log
        return "encourage_reset"
