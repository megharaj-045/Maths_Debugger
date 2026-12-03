"""Rule-based bug classifier with optional LLM fallback.

Classifies algebraic errors into:
- sign_error
- arithmetic_slip
- wrong_formula
- dropped_term
- other
"""

from __future__ import annotations

import re
from typing import List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _safe_parse(s: str, evaluate: bool = True) -> Optional[sp.Expr]:
    try:
        return parse_expr(s.replace("^", "**"), transformations=TRANSFORMATIONS, evaluate=evaluate)
    except Exception:
        return None


def _to_diff_expr(line_str: str) -> Optional[sp.Expr]:
    """Convert 'LHS = RHS' into LHS - RHS."""
    if "=" in line_str:
        parts = line_str.split("=")
        if len(parts) != 2:
            return None
        lhs = _safe_parse(parts[0])
        rhs = _safe_parse(parts[1])
        if lhs is None or rhs is None:
            return None
        return sp.expand(lhs - rhs)
    return _safe_parse(line_str)


def _raw_terms(line_str: str) -> List[sp.Expr]:
    """Extract un-collapsed additive terms across LHS and RHS for sign/dropped-term checks."""
    terms: List[sp.Expr] = []
    sides = line_str.split("=") if "=" in line_str else [line_str]
    for side in sides:
        expr = _safe_parse(side, evaluate=False)
        if expr is None:
            continue
        if isinstance(expr, sp.Add):
            terms.extend(expr.args)
        elif expr != 0:
            terms.append(expr)
    return terms


def classify_bug(
    prev_line: str,
    bug_line: str,
    expected_final: Optional[str] = None,
) -> str:
    """Classify the bug using deterministic SymPy rules before any LLM fallback."""
    if "sqrt" in bug_line.lower():
        return "wrong_formula"

    prev_first = prev_line.split(";")[0].strip()
    bug_first = bug_line.split(";")[0].strip()

    prev_diff = _to_diff_expr(prev_first)
    bug_diff = _to_diff_expr(bug_first)

    if prev_diff is not None and bug_diff is not None:
        syms = list(prev_diff.free_symbols | bug_diff.free_symbols)
        sol_prev = sp.solve(prev_diff, syms[0]) if syms else []

        # 1. Sign error: check if flipping the sign of any single un-collapsed term on LHS or RHS
        # restores the previous solution set! (e.g., 3x - 2x = 5 - 7 -> flipping -7 to +7)
        if "=" in bug_first and syms and sol_prev:
            b_lhs_s, b_rhs_s = bug_first.split("=", 1)
            b_lhs_raw = _safe_parse(b_lhs_s, evaluate=False)
            b_rhs_raw = _safe_parse(b_rhs_s, evaluate=False)
            if b_lhs_raw is not None and b_rhs_raw is not None:
                # Flip entire RHS
                if set(sp.solve(b_lhs_raw + b_rhs_raw, syms[0])) == set(sol_prev):
                    return "sign_error"
                # Flip individual terms on RHS
                rhs_terms = b_rhs_raw.args if isinstance(b_rhs_raw, sp.Add) else (b_rhs_raw,)
                for t in rhs_terms:
                    cand_rhs = b_rhs_raw - 2 * t
                    if set(sp.solve(b_lhs_raw - cand_rhs, syms[0])) == set(sol_prev):
                        return "sign_error"
                # Flip individual terms on LHS
                lhs_terms = b_lhs_raw.args if isinstance(b_lhs_raw, sp.Add) else (b_lhs_raw,)
                for t in lhs_terms:
                    cand_lhs = b_lhs_raw - 2 * t
                    if set(sp.solve(cand_lhs - b_rhs_raw, syms[0])) == set(sol_prev):
                        return "sign_error"

            # Also check if student's final value is -expected (or one root of a quadratic flipped sign)
            sol_bug = sp.solve(bug_diff, syms[0])
            if len(sol_bug) == 1 and len(sol_prev) == 1 and sp.simplify(sol_bug[0] + sol_prev[0]) == 0:
                return "sign_error"
            if len(sol_bug) > 1 and len(sol_bug) == len(sol_prev):
                prev_set = set(sol_prev)
                bug_set = set(sol_bug)
                if any((-r) in prev_set and r not in prev_set for r in bug_set):
                    return "sign_error"

        # 2. Dropped term: bug_line has strictly fewer un-collapsed terms than prev_line,
        # unless it was simply evaluating an arithmetic expression on the same side (e.g. 2x = 7 + 3 -> 2x = 12)
        prev_raw = _raw_terms(prev_first)
        bug_raw = _raw_terms(bug_first)
        if len(bug_raw) < len(prev_raw):
            is_same_side_eval = False
            if "=" in prev_first and "=" in bug_first:
                p_l, p_r = prev_first.split("=", 1)
                b_l, b_r = bug_first.split("=", 1)
                # If LHS is unchanged and RHS had multiple numeric terms, it's an arithmetic slip
                if _safe_parse(p_l) == _safe_parse(b_l) and len(_raw_terms(p_r)) > len(_raw_terms(b_r)):
                    is_same_side_eval = True
            if not is_same_side_eval:
                return "dropped_term"

        # 3. Arithmetic slip: difference is numeric or small constant offset
        diff_of_diffs = sp.simplify(prev_diff - bug_diff)
        if diff_of_diffs.is_number and diff_of_diffs != 0:
            return "arithmetic_slip"
        if syms:
            sol_bug = sp.solve(bug_diff, syms[0])
            if sol_prev and sol_bug and len(sol_prev) == 1 and len(sol_bug) == 1:
                if sol_prev[0].is_number and sol_bug[0].is_number:
                    return "arithmetic_slip"

    if re.search(r"[+-]", bug_line):
        return "other"
    return "other"
