"""Deterministic SymPy verification engine for Class 10 algebra.

Design principle:
LLMs read handwriting and talk like teachers; SymPy judges the maths.
For algebra (linear equations, quadratics, pairs of linear equations, and
simplifications), we check whether each consecutive step preserves the
solution set (or algebraic equivalence). For word problems / geometry that
cannot be verified symbolically, we return `llm_fallback_required`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from app.classify import classify_bug
from app.schemas import ProblemType, TranscribedStep, VerificationResult

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def parse_sympy_safe(expr_str: str) -> sp.Expr:
    """Parse a math string into a SymPy expression, supporting 2x, x^2, etc."""
    cleaned = expr_str.strip()
    # Replace unicode minus / multiplication / division if any slipped through
    cleaned = (
        cleaned.replace("−", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("²", "^2")
        .replace("³", "^3")
    )
    return parse_expr(cleaned, transformations=TRANSFORMATIONS)


def parse_equation_or_expr(text: str) -> Tuple[Optional[sp.Eq], Optional[sp.Expr]]:
    """Return (Eq(lhs, rhs), None) if '=' is present, else (None, expr)."""
    if "=" in text:
        parts = text.split("=")
        if len(parts) != 2:
            raise ValueError(f"Expected single '=' in equation: {text}")
        lhs = parse_sympy_safe(parts[0])
        rhs = parse_sympy_safe(parts[1])
        return sp.Eq(lhs, rhs), None
    return None, parse_sympy_safe(text)


def extract_math_equations(text: str) -> List[str]:
    """Extract equation substrings (e.g. '3x - 2x = 5 + 7', 'x = 12') from prose, excluding English words."""
    # Each math side consists of numbers, single-letter vars, operators, parens, spaces
    # Reject any side containing 2+ consecutive letters (e.g. 'write', 'instead', 'so')
    raw_matches = re.findall(r"([0-9a-zA-Z\s\+\-\*/\^\(\)\.]+=[0-9a-zA-Z\s\+\-\*/\^\(\)\.]+)", text)
    cleaned: List[str] = []
    for m in raw_matches:
        lhs, rhs = m.split("=", 1)
        # Strip leading/trailing English words from lhs/rhs
        lhs_tokens = lhs.strip().split()
        while lhs_tokens and re.search(r"[a-zA-Z]{2,}", lhs_tokens[0]):
            lhs_tokens.pop(0)
        rhs_tokens = rhs.strip().split()
        while rhs_tokens and re.search(r"[a-zA-Z]{2,}", rhs_tokens[-1]):
            rhs_tokens.pop()
        if lhs_tokens and rhs_tokens:
            cand = f"{' '.join(lhs_tokens)} = {' '.join(rhs_tokens)}"
            if not re.search(r"[a-zA-Z]{2,}", cand):
                cleaned.append(cand)
    return cleaned


def _split_multi_clauses(text: str) -> List[str]:
    """Split 'x = 2, x = 3' or 'x = 2; y = 3' or 'x = 2, 3' into clauses."""
    # Handle 'x = 2, 3' -> ['x = 2', 'x = 3']
    m = re.match(r"^\s*([a-zA-Z])\s*=\s*([^,;]+)\s*,\s*([^=;]+)\s*$", text)
    if m and "=" not in m.group(3):
        var, v1, v2 = m.group(1), m.group(2), m.group(3)
        return [f"{var} = {v1}", f"{var} = {v2}"]
    # Split on ';' or 'or' or ',' when each side has '='
    parts = re.split(r"\s*;\s*|\s+or\s+", text, flags=re.IGNORECASE)
    if len(parts) == 1 and text.count("=") >= 2 and "," in text:
        parts = [p.strip() for p in text.split(",")]
    return [p.strip() for p in parts if p.strip()]


def _get_free_symbols(items: List[sp.Basic]) -> List[sp.Symbol]:
    syms = set()
    for it in items:
        syms.update(it.free_symbols)
    return sorted(syms, key=lambda s: s.name)


def _solution_set_single_var(eqs: List[sp.Eq], var: sp.Symbol) -> sp.Set:
    """Compute union of solution sets for one or more equations in one variable."""
    union_set: sp.Set = sp.EmptySet
    for eq in eqs:
        s = sp.solveset(eq.lhs - eq.rhs, var, domain=sp.Complexes)
        union_set = sp.Union(union_set, s)
    return union_set


def _solve_system(eqs: List[sp.Eq], syms: List[sp.Symbol]) -> List[Dict[sp.Symbol, sp.Expr]]:
    """Solve a system of equations, returning list of substitution dicts."""
    sol = sp.solve(eqs, syms, dict=True)
    return sol


def _check_middle_term_split(step_sympy: str, q_eq: sp.Eq, var: sp.Symbol) -> Optional[str]:
    """For quadratics, detect an invalid middle-term split like 2x^2 - 6x + x + 3 = 0.

    Algebraically -6x + x == -5x so solution-set preservation alone passes it,
    but (-6)*(1) = -6 != a*c = 6, so grouping fails on the next line.
    """
    if "=" not in step_sympy:
        return None
    lhs_s, rhs_s = step_sympy.split("=", 1)
    try:
        rhs_e = parse_sympy_safe(rhs_s)
        if rhs_e != 0:
            return None
        lhs_raw = parse_expr(lhs_s.replace("^", "**"), transformations=TRANSFORMATIONS, evaluate=False)
        if not isinstance(lhs_raw, sp.Add) or len(lhs_raw.args) != 4:
            return None
        # Collect the two linear (degree-1) terms
        linear_coeffs = []
        a_coeff = None
        c_coeff = None
        for term in lhs_raw.args:
            deg = sp.degree(term, var)
            if deg == 2:
                a_coeff = sp.simplify(term / (var ** 2))
            elif deg == 1:
                linear_coeffs.append(sp.simplify(term / var))
            elif deg == 0:
                c_coeff = sp.simplify(term)
        if len(linear_coeffs) == 2 and a_coeff is not None and c_coeff is not None:
            b1, b2 = linear_coeffs
            if sp.simplify(b1 * b2 - a_coeff * c_coeff) != 0:
                return (
                    f"Middle-term split check: {b1} and {b2} add to {b1 + b2}, "
                    f"but their product is {b1 * b2} instead of a*c = {a_coeff * c_coeff}."
                )
    except Exception:
        return None
    return None


def _expected_next_hint_for_equation(prev_eq: sp.Eq, var: sp.Symbol) -> str:
    """Compute a clean server-side canonical representation for leak checking."""
    sol = sp.solve(prev_eq, var)
    if len(sol) == 1:
        return f"{var} = {sol[0]}"
    if len(sol) > 1:
        return ", ".join(f"{var} = {s}" for s in sol)
    return str(sp.simplify(prev_eq.lhs - prev_eq.rhs)) + " = 0"


def _build_counter_test(
    question_eqs: List[sp.Eq],
    syms: List[sp.Symbol],
    student_steps: List[TranscribedStep],
    bug_idx: int,
) -> Optional[Dict[str, Any]]:
    """Substitute the student's own answer (or value from bug_line) into the original equation."""
    if not question_eqs or not syms:
        return None

    # Try to extract a concrete value from the student's final step or bug step
    candidate_sub: Dict[sp.Symbol, sp.Expr] = {}
    for step in reversed(student_steps[bug_idx:]):
        clauses = _split_multi_clauses(step.sympy_expr)
        for c in clauses:
            try:
                eq, _ = parse_equation_or_expr(c)
                if eq is not None and len(eq.free_symbols) == 1:
                    s = next(iter(eq.free_symbols))
                    sols = sp.solve(eq, s)
                    if sols:
                        candidate_sub[s] = sols[0]
            except Exception:
                continue
        if candidate_sub:
            break

    # If the bug line itself has a solution (e.g., 2x = 16 -> x = 8)
    if not candidate_sub:
        try:
            clauses = _split_multi_clauses(student_steps[bug_idx].sympy_expr)
            eq, _ = parse_equation_or_expr(clauses[0])
            if eq is not None and len(eq.free_symbols) == 1:
                s = next(iter(eq.free_symbols))
                sols = sp.solve(eq, s)
                if sols:
                    candidate_sub[s] = sols[0]
        except Exception:
            pass

    if not candidate_sub:
        return None

    q_eq = question_eqs[0]
    # Only evaluate numerically if all symbols in q_eq are substituted
    if not q_eq.free_symbols.issubset(candidate_sub.keys()):
        return None

    lhs_val = sp.simplify(q_eq.lhs.subs(candidate_sub))
    rhs_val = sp.simplify(q_eq.rhs.subs(candidate_sub))
    if lhs_val == rhs_val and len(question_eqs) > 1:
        q_eq = question_eqs[1]
        lhs_val = sp.simplify(q_eq.lhs.subs(candidate_sub))
        rhs_val = sp.simplify(q_eq.rhs.subs(candidate_sub))

    sub_str = ", ".join(f"{k} = {v}" for k, v in candidate_sub.items())
    return {
        "substitution": sub_str,
        "equation": f"{q_eq.lhs} = {q_eq.rhs}",
        "lhs_value": str(lhs_val),
        "rhs_value": str(rhs_val),
        "matches": bool(lhs_val == rhs_val),
    }


def verify_solution(
    question_sympy: str,
    problem_type: ProblemType,
    steps: List[TranscribedStep],
) -> VerificationResult:
    """Verify every step transition deterministically using SymPy."""
    if problem_type == "word_or_geometry":
        return VerificationResult(
            status="llm_fallback_required",
            explanation_for_tutor=(
                "Symbolic verification is not available for word problems or geometry; "
                "using LLM-based step check."
            ),
        )

    if not steps:
        return VerificationResult(
            status="incomplete_reasoning",
            explanation_for_tutor="No steps were found in the student's work.",
        )

    try:
        q_clauses = _split_multi_clauses(question_sympy)
        q_parsed = [parse_equation_or_expr(c) for c in q_clauses]
    except Exception as exc:
        return VerificationResult(
            status="llm_fallback_required",
            explanation_for_tutor=f"Could not parse question symbolically ({exc}); falling back to LLM.",
        )

    # 1. Simplification mode: each step is an expression equivalent to question_sympy
    if problem_type == "simplification":
        q_expr = q_parsed[0][1] if q_parsed[0][1] is not None else (q_parsed[0][0].lhs - q_parsed[0][0].rhs)
        prev_expr = q_expr
        good_lines: List[int] = []
        for idx, step in enumerate(steps):
            try:
                eq, expr = parse_equation_or_expr(step.sympy_expr)
                cur_expr = expr if expr is not None else (eq.lhs - eq.rhs)
                if sp.simplify(cur_expr - prev_expr) != 0:
                    bug_type = classify_bug(str(prev_expr), step.sympy_expr, str(prev_expr))
                    return VerificationResult(
                        status="bug_found",
                        bug_line=step.line_no,
                        bug_type=bug_type,
                        good_lines=good_lines,
                        expected_line_sympy=str(sp.simplify(prev_expr)),
                        expected_final_answer=str(sp.simplify(q_expr)),
                        explanation_for_tutor=f"Line {step.line_no} is not algebraically equivalent to the previous line.",
                    )
                good_lines.append(step.line_no)
                prev_expr = cur_expr
            except Exception as exc:
                return VerificationResult(
                    status="bug_found",
                    bug_line=step.line_no,
                    bug_type="other",
                    good_lines=good_lines,
                    expected_line_sympy=str(sp.simplify(prev_expr)),
                    explanation_for_tutor=f"Line {step.line_no} has a syntax or structural issue ({exc}).",
                )
        return VerificationResult(
            status="all_correct",
            good_lines=good_lines,
            expected_final_answer=str(sp.simplify(q_expr)),
            explanation_for_tutor="All simplification steps are algebraically equivalent.",
        )

    # 2. Equation / Quadratic / Linear System mode
    q_eqs: List[sp.Eq] = []
    for eq, expr in q_parsed:
        if eq is not None:
            q_eqs.append(eq)
        elif expr is not None:
            q_eqs.append(sp.Eq(expr, 0))

    syms = _get_free_symbols(q_eqs)
    if not syms:
        return VerificationResult(
            status="llm_fallback_required",
            explanation_for_tutor="No variables found in equation; falling back to LLM.",
        )

    # Single-variable equation / quadratic
    if len(syms) == 1 and len(q_eqs) == 1:
        var = syms[0]
        expected_set = _solution_set_single_var(q_eqs, var)
        expected_final = _expected_next_hint_for_equation(q_eqs[0], var)
        prev_eqs = q_eqs
        good_lines: List[int] = []

        for idx, step in enumerate(steps):
            try:
                clauses = _split_multi_clauses(step.sympy_expr)
                step_eqs: List[sp.Eq] = []
                for c in clauses:
                    eq, expr = parse_equation_or_expr(c)
                    step_eqs.append(eq if eq is not None else sp.Eq(expr, 0))
                cur_set = _solution_set_single_var(step_eqs, var)
            except Exception as exc:
                return VerificationResult(
                    status="bug_found",
                    bug_line=step.line_no,
                    bug_type="other",
                    good_lines=good_lines,
                    expected_line_sympy=expected_final,
                    expected_final_answer=expected_final,
                    explanation_for_tutor=f"Line {step.line_no} could not be parsed as a valid equation ({exc}).",
                )

            if cur_set != expected_set:
                # Special case: student wrote only one root of a quadratic on the final line (e.g. x = 2)
                is_partial_subset = (
                    idx == len(steps) - 1
                    and cur_set != sp.EmptySet
                    and cur_set.is_subset(expected_set)
                )
                if is_partial_subset:
                    return VerificationResult(
                        status="incomplete_reasoning",
                        good_lines=good_lines,
                        expected_final_answer=expected_final,
                        explanation_for_tutor=(
                            f"Every transition so far is valid, but line {step.line_no} only gives "
                            "part of the solution set."
                        ),
                    )

                prev_str = "; ".join(f"{e.lhs} = {e.rhs}" for e in prev_eqs)
                bug_type = classify_bug(prev_str, step.sympy_expr, expected_final)
                counter_test = _build_counter_test(q_eqs, syms, steps, idx)
                return VerificationResult(
                    status="bug_found",
                    bug_line=step.line_no,
                    bug_type=bug_type,
                    good_lines=good_lines,
                    expected_line_sympy=expected_final,
                    expected_final_answer=expected_final,
                    counter_test_data=counter_test,
                    explanation_for_tutor=(
                        f"Line {step.line_no} changes the solution set from {expected_set} to {cur_set}."
                    ),
                )

            # Check quadratic middle-term split product rule (b1*b2 == a*c)
            if problem_type == "quadratic":
                split_err = _check_middle_term_split(step.sympy_expr, q_eqs[0], var)
                if split_err is not None:
                    return VerificationResult(
                        status="bug_found",
                        bug_line=step.line_no,
                        bug_type="sign_error",
                        good_lines=good_lines,
                        expected_line_sympy=expected_final,
                        expected_final_answer=expected_final,
                        explanation_for_tutor=split_err,
                    )

            good_lines.append(step.line_no)
            prev_eqs = step_eqs

        # All transitions preserved the solution set! Now check if final line is actually solved.
        last_clauses = _split_multi_clauses(steps[-1].sympy_expr)
        is_solved = all(
            re.match(rf"^\s*{re.escape(var.name)}\s*=\s*[^a-zA-Z]*$", c)
            or (
                parse_equation_or_expr(c)[0] is not None
                and parse_equation_or_expr(c)[0].lhs == var
                and var not in parse_equation_or_expr(c)[0].rhs.free_symbols
            )
            for c in last_clauses
        )
        if not is_solved:
            return VerificationResult(
                status="incomplete_reasoning",
                good_lines=good_lines,
                expected_final_answer=expected_final,
                explanation_for_tutor="All steps are valid, but the variable has not been isolated yet.",
            )

        return VerificationResult(
            status="all_correct",
            good_lines=good_lines,
            expected_final_answer=expected_final,
            explanation_for_tutor="All steps preserve the solution set and the final answer is correct.",
        )

    # Multi-variable (pair of linear equations)
    system_sols = _solve_system(q_eqs, syms)
    if not system_sols:
        return VerificationResult(
            status="llm_fallback_required",
            explanation_for_tutor="System has no unique symbolic solution; falling back to LLM.",
        )

    true_sol = system_sols[0]
    expected_final = ", ".join(f"{k} = {v}" for k, v in true_sol.items())
    good_lines = []
    prev_str = "; ".join(f"{e.lhs} = {e.rhs}" for e in q_eqs)

    for idx, step in enumerate(steps):
        try:
            clauses = _split_multi_clauses(step.sympy_expr)
            step_eqs = []
            for c in clauses:
                eq, expr = parse_equation_or_expr(c)
                step_eqs.append(eq if eq is not None else sp.Eq(expr, 0))
        except Exception as exc:
            return VerificationResult(
                status="bug_found",
                bug_line=step.line_no,
                bug_type="other",
                good_lines=good_lines,
                expected_final_answer=expected_final,
                explanation_for_tutor=f"Line {step.line_no} could not be parsed ({exc}).",
            )

        # Every equation in this step must be satisfied by the true solution
        satisfied = all(sp.simplify((eq.lhs - eq.rhs).subs(true_sol)) == 0 for eq in step_eqs)
        if not satisfied:
            bug_type = classify_bug(prev_str, step.sympy_expr, expected_final)
            counter_test = _build_counter_test(q_eqs, syms, steps, idx)
            return VerificationResult(
                status="bug_found",
                bug_line=step.line_no,
                bug_type=bug_type,
                good_lines=good_lines,
                expected_line_sympy=expected_final,
                expected_final_answer=expected_final,
                counter_test_data=counter_test,
                explanation_for_tutor=(
                    f"Line {step.line_no} is not satisfied by the true solution of the system."
                ),
            )

        good_lines.append(step.line_no)
        prev_str = step.sympy_expr

    # Check if final step actually gives values for all variables
    final_vars_found = set()
    for c in _split_multi_clauses(steps[-1].sympy_expr):
        eq, _ = parse_equation_or_expr(c)
        if eq is not None and eq.lhs in syms and not eq.rhs.free_symbols:
            final_vars_found.add(eq.lhs)

    if final_vars_found != set(syms):
        return VerificationResult(
            status="incomplete_reasoning",
            good_lines=good_lines,
            expected_final_answer=expected_final,
            explanation_for_tutor="All steps so far are valid, but not all variables have been solved.",
        )

    return VerificationResult(
        status="all_correct",
        good_lines=good_lines,
        expected_final_answer=expected_final,
        explanation_for_tutor="All steps are valid and both variables are solved correctly.",
    )
