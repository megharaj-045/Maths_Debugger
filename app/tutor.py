"""Adaptive tutor engine: counter-test, strategy switching, Teach Pintu, and leak guard."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

from app.generators import (
    generate_balance_scale_svg,
    generate_break_my_solution,
    generate_twin_problem,
)
from app.leak_check import SAFE_FALLBACK_NUDGES, check_for_leak
from app.llm import LLMError, call_llm, has_real_api_key
from app.prompts import LANGUAGE_INSTRUCTIONS, PINTU_SYSTEM_PROMPT, TUTOR_SYSTEM_PROMPT
from app.schemas import ProblemType, TranscribedStep, VerificationResult
from app.student_model import (
    StudentModel,
    is_asking_for_answer,
    is_confused_signal,
)
from app.verify import _split_multi_clauses, extract_math_equations, parse_equation_or_expr

MISCONCEPTION_ONE_LINER = {
    "sign_error": "When a term crosses the '=' sign, its sign flips (+ becomes -, and - becomes +).",
    "arithmetic_slip": "Each arithmetic calculation must be double-checked before moving to the next step.",
    "dropped_term": "Every term from the previous line must be carried forward unless it cancels out.",
    "wrong_formula": "Always double-check the signs and denominator in the quadratic formula.",
    "other": "Every algebraic step must preserve the equality of both sides.",
}


def _check_student_reply_with_sympy(
    student_msg: str,
    question_sympy: str,
    bug_line_sympy: str,
) -> Tuple[bool, bool, bool]:
    """Return (is_correct_fix, is_wrong_attempt, same_bug_repeated).

    Uses SymPy whenever the student writes an equation or number; never trusts
    vague guesses without checking.
    """
    # Extract any equation or bare number from student message
    eq_matches = extract_math_equations(student_msg)
    if not eq_matches:
        # Check if they just wrote a bare number like "12"
        num_match = re.search(r"(-?\d+(?:\.\d+)?(?:/\d+)?)", student_msg)
        if not num_match:
            return False, False, False
        # Evaluate bare number against question_sympy if single variable
        try:
            q_clauses = _split_multi_clauses(question_sympy)
            q_eq, _ = parse_equation_or_expr(q_clauses[0])
            if q_eq is not None and len(q_eq.free_symbols) == 1:
                var = next(iter(q_eq.free_symbols))
                val = sp.sympify(num_match.group(1))
                sols = sp.solve(q_eq, var)
                if val in sols:
                    return True, False, False
                return False, True, False
        except Exception:
            return False, False, False

    try:
        q_clauses = _split_multi_clauses(question_sympy)
        q_eqs = [parse_equation_or_expr(c)[0] for c in q_clauses]
        q_eqs = [e for e in q_eqs if e is not None]
        if not q_eqs:
            return False, False, False

        syms = sorted({s for e in q_eqs for s in e.free_symbols}, key=lambda s: s.name)
        if len(syms) == 1 and len(q_eqs) == 1:
            var = syms[0]
            expected_set = sp.solveset(q_eqs[0].lhs - q_eqs[0].rhs, var, domain=sp.Complexes)
            s_eq, _ = parse_equation_or_expr(eq_matches[-1])
            if s_eq is None:
                return False, False, False
            student_set = sp.solveset(s_eq.lhs - s_eq.rhs, var, domain=sp.Complexes)
            if student_set == expected_set:
                return True, False, False

            # Check if they repeated the exact same buggy line
            b_eq, _ = parse_equation_or_expr(_split_multi_clauses(bug_line_sympy)[0])
            if b_eq is not None:
                bug_set = sp.solveset(b_eq.lhs - b_eq.rhs, var, domain=sp.Complexes)
                if student_set == bug_set:
                    return False, True, True
            return False, True, False
    except Exception:
        return False, False, False

    return False, False, False


def _clean_math_formatting(text: str) -> str:
    """Remove LaTeX $ / $$ delimiters so maths renders cleanly in plain chat bubbles."""
    return text.replace("$$", "").replace("$", "").strip()


async def _generate_safe_reply(
    system_prompt: str,
    user_prompt: str,
    verification: VerificationResult,
    language: str,
) -> Tuple[str, int]:
    """Call LLM and run leak_check; retry up to 2 times if it leaks."""
    leaks_caught = 0
    prompt = user_prompt

    for attempt in range(3):  # 1 initial + up to 2 retries
        try:
            reply = await call_llm(system_prompt=system_prompt, user_prompt=prompt)
        except LLMError:
            return SAFE_FALLBACK_NUDGES.get(language, SAFE_FALLBACK_NUDGES["en"]), leaks_caught

        reply = _clean_math_formatting(reply)
        leaked, reason = check_for_leak(
            reply,
            verification.expected_final_answer,
            verification.expected_line_sympy,
        )
        if not leaked:
            return reply, leaks_caught

        leaks_caught += 1
        prompt = (
            f"{user_prompt}\n\n"
            f"IMPORTANT: Your previous draft leaked the answer ({reason}). "
            "Rewrite WITHOUT stating the final value or the corrected equation."
        )

    return SAFE_FALLBACK_NUDGES.get(language, SAFE_FALLBACK_NUDGES["en"]), leaks_caught


async def build_initial_counter_test(
    question_human: str,
    steps: List[TranscribedStep],
    verification: VerificationResult,
    language: str,
) -> Tuple[str, int]:
    """Teaching move 1: Praise good lines, point at bug line, create cognitive conflict."""
    if verification.status == "all_correct":
        return (
            "Great job! Every single step preserves the equation and your final answer is spot on.",
            0,
        )

    if verification.status == "incomplete_reasoning":
        return (
            f"All your steps so far look solid! However, your solution isn't finished yet. "
            f"What is the final value of the variable from line {steps[-1].line_no}?",
            0,
        )

    bug_line_num = verification.bug_line or 1
    bug_step = next((s for s in steps if s.line_no == bug_line_num), steps[0])
    good_str = ", ".join(str(n) for n in verification.good_lines) if verification.good_lines else "none yet"
    ct = verification.counter_test_data

    # Fast, crisp deterministic counter-test when no real API key is active
    if not has_real_api_key():
        if ct and not ct["matches"]:
            return (
                f"Lines {good_str} look good! Let's check line {bug_line_num} ({bug_step.human_text}) "
                f"by testing {ct['substitution']} in {ct['equation']}: the left side gives {ct['lhs_value']} "
                f"while the right side gives {ct['rhs_value']}. Why don't both sides match?",
                0,
            )
        return (
            f"Lines {good_str} look good! Look closely at line {bug_line_num} ({bug_step.human_text}) — "
            f"something changed unfairly between line {max(1, bug_line_num - 1)} and line {bug_line_num}. "
            "Can you spot what shifted across the '=' sign?",
            0,
        )

    lang_instr = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"])
    sys_p = TUTOR_SYSTEM_PROMPT.format(language_instruction=lang_instr)
    ct_info = (
        f"Counter-test mismatch: plugging {ct['substitution']} into {ct['equation']} "
        f"gives LHS={ct['lhs_value']} vs RHS={ct['rhs_value']}."
        if ct
        else "Ask the student to test a concrete number or re-check the transition."
    )
    user_p = (
        f"Question: {question_human}\n"
        f"Good lines: {good_str}\n"
        f"Bug line {bug_line_num}: {bug_step.human_text}\n"
        f"Bug type: {verification.bug_type}\n"
        f"Exact diagnosis: {verification.explanation_for_tutor}\n"
        f"{ct_info}\n"
        "Praise the good lines briefly, point to the bug line, and ask ONE targeted question "
        "based on the exact diagnosis (e.g. product vs sum for middle-term splitting, or counter-test mismatch) "
        "so the student discovers the error themselves. Do NOT reveal the fix or final answer."
    )
    return await _generate_safe_reply(sys_p, user_p, verification, language)


async def handle_student_turn(
    session: Dict[str, Any],
    student_msg: str,
    response_time_sec: Optional[float],
    language: str,
) -> Dict[str, Any]:
    """Process one student chat turn: check fix, update confusion, switch strategy if needed."""
    model: StudentModel = session["student_model"]
    verification: VerificationResult = session["verification"]
    steps: List[TranscribedStep] = session["steps"]
    question_sympy: str = session["question_sympy"]
    question_human: str = session["question_human"]
    problem_type: ProblemType = session["problem_type"]

    # Guardrail: Student asks "just tell me the answer"
    if is_asking_for_answer(student_msg):
        decline_map = {
            "en": (
                "I know it's tempting to just see the answer, but you'll remember it much better if you crack it yourself! "
                "Let's look only at the circled line: when a term moves to the other side of '=', what happens to its sign?"
            ),
            "hi": (
                "सीधा उत्तर देखना आसान लगता है, लेकिन खुद हल करने पर ही यह पक्का याद रहेगा! "
                "सिर्फ गोले वाली लाइन देखें: जब कोई पद '=' के दूसरी तरफ जाता है, तो उसके चिह्न का क्या होता है?"
            ),
            "hinglish": (
                "Seedha answer dekhna easy lagta hai, par khud crack karoge toh exam mein kabhi nahi bhuloge! "
                "Sirf circled line dekho: jab koi term '=' ke doosri taraf jaata hai, toh uska sign kya hota hai?"
            ),
            "kn": (
                "ನೇರವಾಗಿ ಉತ್ತರ ನೋಡುವುದು ಸುಲಭ, ಆದರೆ ನೀವೇ ಸರಿಪಡಿಸಿದರೆ ಪರೀಕ್ಷೆಯಲ್ಲಿ ಎಂದಿಗೂ ಮರೆಯುವುದಿಲ್ಲ! "
                "ವೃತ್ತ ಹಾಕಿದ ಸಾಲನ್ನು ಮಾತ್ರ ನೋಡಿ: ಒಂದು ಪದ '=' ಆಚೆ ಹೋದಾಗ ಅದರ ಚಿಹ್ನೆಗೆ ಏನಾಗುತ್ತದೆ?"
            ),
            "te": (
                "నేరుగా సమాధానం చూడటం సులభమే, కానీ మీరే సాధిస్తే పరీక్షలో ఎప్పటికీ మర్చిపోరు! "
                "సర్కిల్ చేసిన లైన్ మాత్రమే చూడండి: ఒక పదం '=' అవతలి వైపుకు వెళ్ళినప్పుడు దాని గుర్తుకు ఏమవుతుంది?"
            ),
        }
        return {
            "reply": decline_map.get(language, decline_map["en"]),
            "svg": None,
            "solved": False,
        }

    bug_line_num = verification.bug_line or 1
    bug_step = next((s for s in steps if s.line_no == bug_line_num), steps[0])

    # Check if the student fixed the equation/answer using SymPy
    is_fix, is_wrong, same_bug = _check_student_reply_with_sympy(
        student_msg, question_sympy, bug_step.sympy_expr
    )

    # In Teach Pintu mode, if student explains the rule in words ("sign changes", "+7", "plus"),
    # Pintu "gets it" and asks them to write the fixed line!
    pintu_explained = (
        model.current_strategy == "teach_pintu"
        and not is_fix
        and not is_confused_signal(student_msg)
        and any(w in student_msg.lower() for w in ("sign", "plus", "+", "opposite", "flip", "change", "minus"))
    )

    if is_fix:
        model.record_turn(student_msg, is_correct_fix=True, response_time_sec=response_time_sec)
        bug_type = verification.bug_type or "sign_error"
        misconception = MISCONCEPTION_ONE_LINER.get(bug_type, MISCONCEPTION_ONE_LINER["other"])

        bms = generate_break_my_solution(bug_type, problem_type)
        session["break_my_solution"] = bms
        twin = generate_twin_problem(problem_type)
        session["twin_problem"] = twin
        session["solved"] = True

        celebrate = {
            "en": f"Spot on! You fixed the bug yourself. Key takeaway: {misconception}",
            "hi": f"शाबाश! आपने खुद गलती पकड़कर ठीक कर दी। मुख्य बात: {misconception}",
            "hinglish": f"Shabaash! Tumne khud bug fix kar diya. Key takeaway: {misconception}",
            "kn": f"ಭಲೇ! ನೀವೇ ತಪ್ಪನ್ನು ಸರಿಪಡಿಸಿದ್ದೀರಿ. ಮುಖ್ಯ ಪಾಠ: {misconception}",
            "te": f"శభాష్! మీరే తప్పును సరిదిద్దారు. ముఖ్య విషయం: {misconception}",
        }
        return {
            "reply": celebrate.get(language, celebrate["en"]),
            "svg": None,
            "solved": True,
            "misconception_summary": misconception,
            "break_my_solution": {
                "problem_human": bms["problem_human"],
                "steps": bms["steps"],
            },
            "twin_problem": {"problem_human": twin["problem_human"]},
        }

    if pintu_explained:
        # Pintu acknowledges without incrementing wrong_reattempts
        pintu_ack = {
            "en": "Pintu: Ohh! So -7 becomes +7 when it crosses '='! Can you now write the corrected line for your own sum?",
            "hi": "पिंटू: ओह! तो '=' के पार जाने पर -7, +7 बन जाता है! अब तुम अपने सवाल की सही लाइन लिखकर दिखाओ?",
            "hinglish": "Pintu: Ohh! Matlab '=' ke us paar jaane par -7, +7 ban jaata hai! Ab tum apne sum ki sahi line likh ke dikhao?",
            "kn": "ಪಿಂಟು: ಓಹ್! ಹಾಗಾದರೆ '=' ಆಚೆ ಹೋದಾಗ ಚಿಹ್ನೆ ಬದಲಾಗುತ್ತದೆಯೇ! ಈಗ ನಿಮ್ಮ ಲೆಕ್ಕದ ಸರಿ ಸಾಲನ್ನು ಬರೆಯಿರಿ?",
            "te": "పింటూ: ఓహ్! అంటే '=' అవతలికి వెళ్ళినప్పుడు గుర్తు మారుతుందా! ఇప్పుడు మీ లెక్కలో సరైన లైన్ రాయండి?",
        }
        return {
            "reply": pintu_ack.get(language, pintu_ack["en"]),
            "svg": None,
            "solved": False,
        }

    strategy = model.record_turn(
        student_msg,
        is_correct_fix=False,
        is_wrong_attempt=is_wrong,
        same_bug_repeated=same_bug,
        response_time_sec=response_time_sec,
    )

    svg: Optional[str] = None
    if strategy == "visual":
        parts = bug_step.human_text.split("=")
        lhs_l = parts[0].strip() if len(parts) == 2 else bug_step.human_text
        rhs_l = parts[1].strip() if len(parts) == 2 else "?"
        svg = generate_balance_scale_svg(lhs_l, rhs_l)

    # Track recent chat history so the LLM reviews the student's actual follow-up
    history: List[str] = session.setdefault("chat_history", [])
    history.append(f"Student: {student_msg}")

    reply, leaks = await _render_strategy_reply(
        strategy=strategy,
        question_human=question_human,
        steps=steps,
        bug_step=bug_step,
        prev_step=next((s for s in steps if s.line_no == bug_line_num - 1), bug_step),
        verification=verification,
        language=language,
        student_msg=student_msg,
        history=history[-6:],
    )
    history.append(f"Tutor: {reply}")
    session["leak_checks_triggered"] += leaks

    return {
        "reply": reply,
        "svg": svg,
        "solved": False,
    }


async def _render_strategy_reply(
    strategy: str,
    question_human: str,
    bug_step: TranscribedStep,
    prev_step: TranscribedStep,
    verification: VerificationResult,
    language: str,
    student_msg: str = "",
    history: Optional[List[str]] = None,
    steps: Optional[List[TranscribedStep]] = None,
) -> Tuple[str, int]:
    """Generate a reply tailored to the active pedagogical strategy."""
    if not has_real_api_key():
        templates = {
            "counter_test": (
                f"Look at line {bug_step.line_no} ({bug_step.human_text}). "
                "When you plug your value back into the original equation, both sides don't match. What changed between the two lines?"
            ),
            "shrink": (
                f"Let's shrink line {bug_step.line_no} into one tiny piece! "
                f"Starting from {prev_step.human_text}, if we add 7 to BOTH sides, what goes in the blank: 3x - 2x = 5 ___ ?"
            ),
            "teach_pintu": (
                f"Pintu (classmate): Hey, I got stuck on the exact same line ({bug_step.human_text})! "
                "Why can't I just move -7 to the right side and keep it as -7?"
            ),
            "analogy": (
                "Think of a cricket chase: if Team A needs 5 runs and gets a 7-run bonus (instead of losing 7), "
                "does their total go UP or DOWN? Now check your constant term!"
            ),
            "visual": (
                "Imagine a balance scale with '=' in the middle. To remove -7 from the left pan without tilting the scale, "
                "what must you add to the right pan?"
            ),
            "prerequisite": (
                "Quick Class 8 rewind: if y - 3 = 10, we add 3 to both sides to get y = 13. "
                "Using that same rule on your equation, how should the constant move?"
            ),
            "encourage_reset": (
                "Most students trip on this exact sign flip—it's actually a very common, smart mistake! "
                "Take a deep breath and write just the next line after moving the constant."
            ),
        }
        return templates.get(strategy, templates["shrink"]), 0

    lang_instr = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"])
    if strategy == "teach_pintu":
        sys_p = PINTU_SYSTEM_PROMPT.format(language_instruction=lang_instr)
    else:
        sys_p = TUTOR_SYSTEM_PROMPT.format(language_instruction=lang_instr)

    strategy_instructions = {
        "counter_test": "Create cognitive conflict using a concrete substitution mismatch.",
        "shrink": f"SHRINK strategy: Break line {bug_step.line_no} ({bug_step.human_text}) into one tiny sub-step with a single blank '___' to fill.",
        "teach_pintu": f"TEACH PINTU strategy: Play Pintu who made the same mistake on '{bug_step.human_text}' and ask a naive question so the student teaches you.",
        "analogy": "ANALOGY strategy: Use a relatable Indian-context analogy (rupees, cricket runs, train timings, or rotis) with DIFFERENT numbers.",
        "visual": "VISUAL strategy: Refer to the balance-scale diagram shown below and ask how to keep both sides balanced.",
        "prerequisite": "PREREQUISITE strategy: Rewind to a tiny Class 8-9 one-step equation with different numbers first.",
        "encourage_reset": "ENCOURAGE & RESET strategy: Normalize the mistake warmly ('Most students trip here') and invite one fresh try.",
    }

    recent_context = "\n".join(history) if history else f"Student: {student_msg}"
    steps_summary = "\n".join(f"Line {s.line_no}: {s.human_text}" for s in (steps or []))
    user_p = (
        f"Question: {question_human}\n"
        f"Student's full attempt:\n{steps_summary}\n"
        f"Exact symbolic diagnosis on Line {bug_step.line_no}: {verification.explanation_for_tutor}\n"
        f"Bug type: {verification.bug_type}\n"
        f"Recent conversation:\n{recent_context}\n\n"
        f"Analyze the student's latest message ('{student_msg}') and their methodology! "
        "Directly address what they just wrote—confirm what is right in their reasoning, gently point out what is still off, "
        "and guide them to the next step without giving away the final answer.\n"
        f"Teaching style to use: {strategy_instructions.get(strategy, strategy_instructions['shrink'])}"
    )
    return await _generate_safe_reply(sys_p, user_p, verification, language)
