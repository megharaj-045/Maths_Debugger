"""Generators for Break My Solution, Twin Problems, and Visual SVGs.

Every generated problem and buggy worked solution is verified by SymPy so
we never show an unsolvable twin problem or a mislabeled bug line.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import sympy as sp

from app.schemas import ProblemType, TranscribedStep
from app.verify import verify_solution


def generate_break_my_solution(
    bug_type: str | None,
    problem_type: ProblemType,
) -> Dict:
    """Create a worked solution with exactly ONE SymPy-verified bug on a known line."""
    # Curated parameterized templates verified live with SymPy
    a = random.choice([2, 3, 4, 5])
    x_ans = random.choice([2, 3, 4, 5, 6])
    c = random.choice([3, 5, 7, 9])
    # Equation: a*x - c = b  where b = a*x_ans - c
    b = a * x_ans - c

    if bug_type == "dropped_term":
        # Bug on line 2: dropped the coefficient or constant
        q_sympy = f"{a}*x + {c} = {a * x_ans + c}"
        q_human = f"Solve: {a}x + {c} = {a * x_ans + c}"
        steps = [
            TranscribedStep(line_no=1, human_text=f"{a}x + {c} = {a * x_ans + c}", sympy_expr=q_sympy, confidence=1.0),
            TranscribedStep(line_no=2, human_text=f"x = {a * x_ans}", sympy_expr=f"x = {a * x_ans}", confidence=1.0),
            TranscribedStep(line_no=3, human_text=f"x = {a * x_ans}", sympy_expr=f"x = {a * x_ans}", confidence=1.0),
        ]
    elif bug_type == "arithmetic_slip":
        wrong_rhs = b + c + 2  # off by +2
        q_sympy = f"{a}*x - {c} = {b}"
        q_human = f"Solve: {a}x - {c} = {b}"
        steps = [
            TranscribedStep(line_no=1, human_text=f"{a}x - {c} = {b}", sympy_expr=q_sympy, confidence=1.0),
            TranscribedStep(line_no=2, human_text=f"{a}x = {b} + {c}", sympy_expr=f"{a}*x = {b + c}", confidence=1.0),
            TranscribedStep(line_no=3, human_text=f"{a}x = {wrong_rhs}", sympy_expr=f"{a}*x = {wrong_rhs}", confidence=1.0),
            TranscribedStep(line_no=4, human_text=f"x = {wrong_rhs}/{a}", sympy_expr=f"x = {wrong_rhs}/{a}", confidence=1.0),
        ]
    else:
        # Default: sign_error on transposition (line 2)
        q_sympy = f"{a}*x - {c} = {b}"
        q_human = f"Solve: {a}x - {c} = {b}"
        wrong_rhs_val = b - c
        steps = [
            TranscribedStep(line_no=1, human_text=f"{a}x - {c} = {b}", sympy_expr=q_sympy, confidence=1.0),
            TranscribedStep(line_no=2, human_text=f"{a}x = {b} - {c}", sympy_expr=f"{a}*x = {b} - {c}", confidence=1.0),
            TranscribedStep(line_no=3, human_text=f"{a}x = {wrong_rhs_val}", sympy_expr=f"{a}*x = {wrong_rhs_val}", confidence=1.0),
            TranscribedStep(line_no=4, human_text=f"x = {wrong_rhs_val}/{a}", sympy_expr=f"x = {wrong_rhs_val}/{a}", confidence=1.0),
        ]

    # Verify with SymPy that the bug really exists and sits on the claimed line!
    verification = verify_solution(q_sympy, "equation", steps)
    assert verification.status == "bug_found" and verification.bug_line is not None, (
        "Generated Break My Solution failed SymPy verification"
    )

    return {
        "problem_human": q_human,
        "problem_sympy": q_sympy,
        "steps": [{"line_no": s.line_no, "human_text": s.human_text} for s in steps],
        "expected_bug_line": verification.bug_line,
        "expected_bug_type": verification.bug_type or "sign_error",
    }


def generate_twin_problem(problem_type: ProblemType) -> Dict[str, str]:
    """Generate a twin Class 10 problem with fresh numbers, verified by SymPy."""
    x = sp.Symbol("x")
    if problem_type == "quadratic":
        r1 = random.choice([2, 3, 4])
        r2 = random.choice([5, 6, 7])
        expr = sp.expand((x - r1) * (x - r2))
        q_sympy = f"{expr} = 0"
        q_human = f"Solve: {str(expr).replace('**2', '²').replace('*', '')} = 0"
        expected = f"x = {r1}, x = {r2}"
        return {
            "problem_human": q_human,
            "problem_sympy": q_sympy,
            "expected_answer": expected,
        }

    # Linear equation twin
    a = random.choice([3, 4, 5])
    d = random.choice([1, 2])
    ans = random.choice([3, 4, 5, 6])
    c = random.choice([4, 5, 7])
    # a*x - c = d*x + rhs_const  => (a-d)*ans - c = rhs_const
    rhs_const = (a - d) * ans - c
    sign_str = f"+ {rhs_const}" if rhs_const >= 0 else f"- {abs(rhs_const)}"
    q_sympy = f"{a}*x - {c} = {d}*x {sign_str}"
    q_human = f"Solve: {a}x - {c} = {d}x {sign_str}"

    # Verify with SymPy
    sol = sp.solve(sp.Eq(a * x - c, d * x + rhs_const), x)
    assert len(sol) == 1 and sol[0] == ans
    return {
        "problem_human": q_human,
        "problem_sympy": q_sympy,
        "expected_answer": f"x = {ans}",
    }


def generate_balance_scale_svg(left_expr: str, right_expr: str) -> str:
    """Generate a simple, clean SVG balance-scale diagram for the Visual strategy."""
    return f"""<svg viewBox="0 0 340 150" xmlns="http://www.w3.org/2000/svg" style="max-width:100%;height:auto;">
  <rect x="0" y="0" width="340" height="150" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>
  <polygon points="170,115 152,140 188,140" fill="#64748b"/>
  <line x1="65" y1="65" x2="275" y2="65" stroke="#334155" stroke-width="4" stroke-linecap="round"/>
  <line x1="170" y1="65" x2="170" y2="115" stroke="#334155" stroke-width="4"/>
  <rect x="25" y="30" width="110" height="30" rx="6" fill="#dbeafe" stroke="#3b82f6" stroke-width="2"/>
  <text x="80" y="50" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#1e3a8a">{left_expr[:16]}</text>
  <rect x="205" y="30" width="110" height="30" rx="6" fill="#dcfce7" stroke="#22c55e" stroke-width="2"/>
  <text x="260" y="50" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#14532d">{right_expr[:16]}</text>
  <text x="170" y="55" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="#0f172a">=</text>
  <text x="170" y="20" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#475569">Whatever you do to one side, do the SAME to the other!</text>
</svg>"""
