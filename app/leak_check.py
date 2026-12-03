"""Hint safety / leak guard.

Before showing any tutor message to the student, check that it does NOT
leak the hidden final answer or the fully corrected bug line.
Uses regex + SymPy equivalence checks against `expected_line_sympy` and
`expected_final_answer`.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import sympy as sp

from app.verify import _split_multi_clauses, extract_math_equations, parse_equation_or_expr


def _extract_candidate_values(expected_str: Optional[str]) -> List[Tuple[str, str]]:
    """Extract (var, val_str) pairs like ('x', '12') from 'x = 12' or 'x = 2, x = 3'."""
    if not expected_str:
        return []
    pairs: List[Tuple[str, str]] = []
    for clause in _split_multi_clauses(expected_str):
        m = re.match(r"^\s*([a-zA-Z])\s*=\s*(.+?)\s*$", clause)
        if m:
            pairs.append((m.group(1), m.group(2)))
    return pairs


def _extract_equations_in_text(text: str) -> List[str]:
    """Find equation-like substrings (e.g. 'x = 12', '3x - 2x = 5 + 7') in tutor prose."""
    return re.findall(r"[a-zA-Z0-9\s\+\-\*/\^\(\)]+=\s*[a-zA-Z0-9\s\+\-\*/\^\(\)\.]+", text)


def check_for_leak(
    tutor_message: str,
    expected_final_answer: Optional[str],
    expected_line_sympy: Optional[str] = None,
) -> Tuple[bool, str]:
    """Return (leaked, reason).

    Detects:
    1. Direct statement of final answer like 'x = 12', 'answer is 12', 'x is 12'.
    2. An equation in the tutor message that is algebraically equivalent to the
       corrected line / final answer (using SymPy).
    """
    msg_lower = tutor_message.lower()

    # 1. Check direct variable = value leaks (e.g. x = 12, x is 12, answer is 12)
    pairs = _extract_candidate_values(expected_final_answer)
    for var, val_str in pairs:
        # Match 'x = 12', 'x=12', 'x is 12' (with word boundary so 'x = 120' doesn't false-positive on '12')
        pattern_eq = rf"\b{re.escape(var.lower())}\s*(?:=|is|equals)\s*{re.escape(val_str.lower())}\b"
        if re.search(pattern_eq, msg_lower):
            return True, f"Leaked final answer '{var} = {val_str}'"

        # Match 'answer is 12' or 'equals 12'
        pattern_ans = rf"\b(?:answer|solution|value|root|roots)\s+(?:is|are|=)\s*{re.escape(val_str.lower())}\b"
        if re.search(pattern_ans, msg_lower):
            return True, f"Leaked final answer value '{val_str}'"

    # 2. SymPy equivalence check on any equation written inside the tutor's message
    target_strs = [s for s in (expected_line_sympy, expected_final_answer) if s]
    target_eqs: List[sp.Eq] = []
    for t_str in target_strs:
        for clause in _split_multi_clauses(t_str):
            try:
                eq, _ = parse_equation_or_expr(clause)
                if eq is not None:
                    target_eqs.append(eq)
            except Exception:
                continue

    if target_eqs:
        for eq_snippet in extract_math_equations(tutor_message):
            try:
                eq_msg, _ = parse_equation_or_expr(eq_snippet)
                if eq_msg is None or not eq_msg.free_symbols:
                    continue
                sym = next(iter(eq_msg.free_symbols))
                sol_msg = sp.solveset(eq_msg.lhs - eq_msg.rhs, sym, domain=sp.Complexes)
                for t_eq in target_eqs:
                    if sym in t_eq.free_symbols:
                        sol_target = sp.solveset(t_eq.lhs - t_eq.rhs, sym, domain=sp.Complexes)
                        if sol_msg == sol_target and sol_msg != sp.EmptySet:
                            return True, f"Equation '{eq_snippet.strip()}' in reply is equivalent to the corrected answer"
            except Exception:
                continue

    return False, ""


SAFE_FALLBACK_NUDGES = {
    "en": "Let's check the signs and numbers in that circled line carefully. Try writing the corrected line or your updated answer!",
    "hi": "गोले वाली लाइन के चिह्न और संख्याओं को ध्यान से देखें। अपनी सुधारी हुई लाइन या नया उत्तर लिखकर बताएं!",
    "hinglish": "Circled line ke signs aur numbers ko dhyan se dekho. Apni corrected line ya naya answer likh ke batao!",
    "kn": "ವೃತ್ತ ಹಾಕಿದ ಸಾಲಿನ ಚಿಹ್ನೆಗಳು ಮತ್ತು ಸಂಖ್ಯೆಗಳನ್ನು ಗಮನವಿಟ್ಟು ನೋಡಿ. ಸರಿಪಡಿಸಿದ ಸಾಲು ಅಥವಾ ನಿಮ್ಮ ಹೊಸ ಉತ್ತರವನ್ನು ಬರೆಯಿರಿ!",
    "te": "సర్కిల్ చేసిన లైన్‌లోని గుర్తులు మరియు సంఖ్యలను జాగ్రత్తగా చూడండి. సరిదిద్దిన లైన్ లేదా మీ కొత్త సమాధానాన్ని రాయండి!",
}
