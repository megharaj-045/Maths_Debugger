"""FastAPI application for Maths Debugger."""

from __future__ import annotations

import base64
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict

import sympy as sp
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.i18n import I18N
from app.llm import LLMError, has_real_api_key
from app.schemas import (
    BreakMySolutionGuessRequest,
    ConfirmStepsRequest,
    ChatRequest,
    DebuggerSnapshot,
    TutorReplyResponse,
    TwinAnswerRequest,
)
from app.student_model import StudentModel
from app.transcribe import transcribe_attempt
from app.tutor import build_initial_counter_test, handle_student_turn
from app.verify import _split_multi_clauses, parse_equation_or_expr, verify_solution

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"

app = FastAPI(title="Maths Debugger", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

# In-memory session store (no database, per spec)
SESSIONS: Dict[str, Dict[str, Any]] = {}


def _snapshot(session: Dict[str, Any]) -> DebuggerSnapshot:
    model: StudentModel = session["student_model"]
    v = session["verification"]
    return DebuggerSnapshot(
        bug_line=v.bug_line,
        bug_type=v.bug_type,
        good_lines=v.good_lines,
        confusion_score=model.confusion_score,
        confusion_history=model.confusion_history,
        path=model.path,
        current_strategy=model.current_strategy,
        strategies_tried=model.strategies_tried,
        leak_checks_triggered=session.get("leak_checks_triggered", 0),
        verification_mode="LLM Fallback (word/geometry)" if v.status == "llm_fallback_required" else "SymPy Symbolic",
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/i18n")
async def get_i18n() -> Dict[str, Any]:
    return I18N


@app.get("/api/demo-scripts")
async def get_demo_scripts() -> Dict[str, Any]:
    """Scripted student replies for Demo Mode (all sent through the real backend)."""
    return {
        "sample_file": "sample_linear.png",
        "question": "Solve: 3x - 7 = 2x + 5",
        "student_a": {
            "name": "Student A (Quick)",
            "replies": [
                "Oh! Moving -7 to the right side should make it +7, so 3x - 2x = 5 + 7, which gives x = 12.",
            ],
            "bms_explanation": "When moving a negative term across '=', its sign must flip to positive.",
        },
        "student_b": {
            "name": "Student B (Confused)",
            "replies": [
                "I don't get it, why doesn't x = -2 work?",
                "Still confused, isn't 5 - 7 = -2?",
                "Oh! Because -7 is on the left, when it jumps across '=' it becomes +7! So 3x - 2x = 5 + 7, x = 12.",
            ],
        },
    }


@app.post("/api/upload")
async def upload_photo(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
) -> Dict[str, Any]:
    """Read an uploaded photo (or sample image) and return transcribed steps for confirmation."""
    if file is not None:
        if not has_real_api_key():
            raise HTTPException(
                status_code=400,
                detail=(
                    "To scan uploaded photos in real time, please set LLM_PROVIDER and LLM_API_KEY in your .env file "
                    "and restart the server. Demo buttons work offline."
                ),
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        img_data_url = f"data:{file.content_type or 'image/jpeg'};base64,{base64.b64encode(raw_bytes).decode('utf-8')}"
    elif sample_name:
        sample_path = SAMPLES_DIR / Path(sample_name).name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found.")
        raw_bytes = sample_path.read_bytes()
        img_data_url = f"/samples/{sample_path.name}"
    else:
        raise HTTPException(status_code=400, detail="Please upload a photo or select a sample.")

    try:
        transcription = await transcribe_attempt(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if transcription.image_quality in ("blurry", "unreadable") or not transcription.steps:
        raise HTTPException(
            status_code=422,
            detail="The photo looks blurry or unreadable. Please retake a clearer photo with good lighting.",
        )

    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {
        "session_id": session_id,
        "transcription": transcription,
        "leak_checks_triggered": 0,
        "solved": False,
    }

    return {
        "session_id": session_id,
        "image_url": img_data_url,
        "transcription": transcription.model_dump(),
    }


@app.post("/api/confirm", response_model=TutorReplyResponse)
async def confirm_steps(req: ConfirmStepsRequest) -> TutorReplyResponse:
    """Confirm (possibly edited) steps, run SymPy verification, and return Teaching Move 1."""
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Please upload a photo first.")

    verification = verify_solution(req.question_sympy, req.problem_type, req.steps)
    student_model = StudentModel(bug_type=verification.bug_type)

    session.update(
        {
            "question_human": req.question_human,
            "question_sympy": req.question_sympy,
            "problem_type": req.problem_type,
            "steps": req.steps,
            "verification": verification,
            "student_model": student_model,
            "solved": verification.status == "all_correct",
        }
    )

    reply, leaks = await build_initial_counter_test(
        req.question_human, req.steps, verification, req.language
    )
    session["leak_checks_triggered"] += leaks

    return TutorReplyResponse(
        session_id=req.session_id,
        reply=reply,
        solved=verification.status == "all_correct",
        debugger=_snapshot(session),
    )


@app.post("/api/chat", response_model=TutorReplyResponse)
async def chat_turn(req: ChatRequest) -> TutorReplyResponse:
    """Handle one student reply, update confusion score, and adapt strategy."""
    session = SESSIONS.get(req.session_id)
    if not session or "student_model" not in session:
        raise HTTPException(status_code=404, detail="Active session not found.")

    result = await handle_student_turn(
        session=session,
        student_msg=req.message,
        response_time_sec=req.response_time_sec,
        language=req.language,
    )

    summary = None
    if result.get("solved"):
        model: StudentModel = session["student_model"]
        v = session["verification"]
        worked_strats = [s.strategy for s in model.strategies_tried if s.worked]
        summary = {
            "bug_type": v.bug_type or "none",
            "confusion_history": model.confusion_history,
            "strategies_tried": [s.strategy for s in model.strategies_tried],
            "strategy_that_worked": worked_strats[-1] if worked_strats else model.current_strategy,
            "path": model.path,
        }

    return TutorReplyResponse(
        session_id=req.session_id,
        reply=result["reply"],
        svg=result.get("svg"),
        solved=result.get("solved", False),
        misconception_summary=result.get("misconception_summary"),
        debugger=_snapshot(session),
        break_my_solution=result.get("break_my_solution"),
        twin_problem=result.get("twin_problem"),
        session_summary=summary,
    )


@app.post("/api/simulate-step")
async def simulate_uploaded_photo_step(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run Quick or Confused scripted student replies on ANY uploaded photo via the real backend."""
    session_id = payload.get("session_id", "")
    mode = payload.get("mode", "quick")
    step_index = int(payload.get("step_index", 0))
    language = payload.get("language", "en")

    session = SESSIONS.get(session_id)
    if not session or "student_model" not in session:
        raise HTTPException(status_code=404, detail="Active session not found.")

    v = session["verification"]
    expected = v.expected_final_answer or "x = 0"

    if mode == "quick":
        student_msg = f"Oh, I see the mistake on line {v.bug_line or 1}! Fixing it gives {expected}."
        done = True
    else:
        confused_msgs = [
            "I don't get it, why doesn't my line work?",
            "Still confused, can you break it down more?",
            f"Ohh, now I get it! Fixing the bug gives {expected}.",
        ]
        idx = min(step_index, len(confused_msgs) - 1)
        student_msg = confused_msgs[idx]
        done = idx >= len(confused_msgs) - 1

    result = await handle_student_turn(
        session=session,
        student_msg=student_msg,
        response_time_sec=4.0 if mode == "quick" else 18.0,
        language=language,
    )

    summary = None
    if result.get("solved"):
        model: StudentModel = session["student_model"]
        worked_strats = [s.strategy for s in model.strategies_tried if s.worked]
        summary = {
            "bug_type": v.bug_type or "none",
            "confusion_history": model.confusion_history,
            "strategies_tried": [s.strategy for s in model.strategies_tried],
            "strategy_that_worked": worked_strats[-1] if worked_strats else model.current_strategy,
            "path": model.path,
        }

    tutor_resp = TutorReplyResponse(
        session_id=session_id,
        reply=result["reply"],
        svg=result.get("svg"),
        solved=result.get("solved", False),
        misconception_summary=result.get("misconception_summary"),
        debugger=_snapshot(session),
        break_my_solution=result.get("break_my_solution"),
        twin_problem=result.get("twin_problem"),
        session_summary=summary,
    )
    return {
        "student_message": student_msg,
        "done": done,
        "tutor": tutor_resp.model_dump(),
    }


@app.post("/api/break-my-solution")
async def check_break_my_solution(req: BreakMySolutionGuessRequest) -> Dict[str, Any]:
    """Check whether the student spotted the SymPy-verified bug line in Break My Solution."""
    session = SESSIONS.get(req.session_id)
    if not session or "break_my_solution" not in session:
        raise HTTPException(status_code=404, detail="No Break My Solution challenge in this session.")

    bms = session["break_my_solution"]
    correct_line = bms["expected_bug_line"]
    if req.guessed_line == correct_line:
        return {
            "correct": True,
            "message": (
                f"Nailed it! Line {correct_line} is indeed the bug ({bms['expected_bug_type']}). "
                "Spotting errors in someone else's work means you've mastered this!"
            ),
        }
    return {
        "correct": False,
        "message": (
            f"Not quite — line {req.guessed_line} actually preserves the equation. "
            "Check each line from top to bottom and look for where the sign or arithmetic broke!"
        ),
    }


@app.post("/api/twin-answer")
async def check_twin_answer(req: TwinAnswerRequest) -> Dict[str, Any]:
    """Verify the student's answer to the twin problem using SymPy."""
    session = SESSIONS.get(req.session_id)
    if not session or "twin_problem" not in session:
        raise HTTPException(status_code=404, detail="No twin problem in this session.")

    twin = session["twin_problem"]
    try:
        q_eq, _ = parse_equation_or_expr(_split_multi_clauses(twin["problem_sympy"])[0])
        sym = next(iter(q_eq.free_symbols))
        expected_set = sp.solveset(q_eq.lhs - q_eq.rhs, sym, domain=sp.Complexes)

        ans_text = req.answer.strip()
        if "=" not in ans_text:
            ans_text = f"{sym.name} = {ans_text}"
        s_clauses = _split_multi_clauses(ans_text)
        s_set: sp.Set = sp.EmptySet
        for c in s_clauses:
            s_eq, _ = parse_equation_or_expr(c)
            if s_eq is not None:
                s_set = sp.Union(s_set, sp.solveset(s_eq.lhs - s_eq.rhs, sym, domain=sp.Complexes))

        if s_set == expected_set:
            return {"correct": True, "message": "Awesome! Your twin problem answer is 100% right!"}
        return {"correct": False, "message": "Not quite! Double-check your signs and try again."}
    except Exception:
        return {"correct": False, "message": "Please enter an answer like 'x = 5' or '5'."}
