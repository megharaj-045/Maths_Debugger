"""Unit and end-to-end tests for Maths Debugger."""

from __future__ import annotations

import os
from fastapi.testclient import TestClient

from app.generators import generate_break_my_solution, generate_twin_problem
from app.leak_check import check_for_leak
from app.main import app
from app.schemas import TranscribedStep
from app.student_model import CONFUSED_STRATEGIES, StudentModel
from app.verify import verify_solution


def _steps(exprs: list[str]) -> list[TranscribedStep]:
    return [
        TranscribedStep(line_no=i + 1, human_text=e, sympy_expr=e, confidence=0.95)
        for i, e in enumerate(exprs)
    ]


def test_verify_valid_solution():
    res = verify_solution("3*x - 7 = 2*x + 5", "equation", _steps(["3*x - 7 = 2*x + 5", "3*x - 2*x = 5 + 7", "x = 12"]))
    assert res.status == "all_correct"
    assert res.bug_line is None


def test_verify_valid_alternative_method():
    # Student adds 7 first instead of subtracting 2x first -> still valid!
    res = verify_solution("3*x - 7 = 2*x + 5", "equation", _steps(["3*x - 7 = 2*x + 5", "3*x = 2*x + 12", "x = 12"]))
    assert res.status == "all_correct"


def test_verify_sign_error_and_counter_test():
    res = verify_solution("3*x - 7 = 2*x + 5", "equation", _steps(["3*x - 7 = 2*x + 5", "3*x - 2*x = 5 - 7", "x = -2"]))
    assert res.status == "bug_found"
    assert res.bug_line == 2
    assert res.bug_type == "sign_error"
    assert res.good_lines == [1]
    assert res.counter_test_data is not None
    assert res.counter_test_data["matches"] is False


def test_verify_arithmetic_slip():
    res = verify_solution("2*x - 3 = 7", "equation", _steps(["2*x - 3 = 7", "2*x = 7 + 3", "2*x = 12", "x = 6"]))
    assert res.status == "bug_found"
    assert res.bug_line == 3
    assert res.bug_type == "arithmetic_slip"


def test_verify_dropped_term():
    res = verify_solution("2*x + 5 = 11", "equation", _steps(["2*x + 5 = 11", "2*x = 11"]))
    assert res.status == "bug_found"
    assert res.bug_line == 2
    assert res.bug_type == "dropped_term"


def test_verify_incomplete_reasoning_quadratic():
    res = verify_solution("x^2 - 5*x + 6 = 0", "quadratic", _steps(["x^2 - 5*x + 6 = 0", "(x - 2)*(x - 3) = 0", "x = 2"]))
    assert res.status == "incomplete_reasoning"


def test_verify_quadratic_wrong_middle_term_split():
    res = verify_solution(
        "2*x^2 - 5*x + 3 = 0",
        "quadratic",
        _steps(["2*x^2 - 5*x + 3 = 0", "2*x^2 - 6*x + x + 3 = 0", "2*x*(x - 3) + 1*(x - 3) = 0"]),
    )
    assert res.status == "bug_found"
    assert res.bug_line == 2
    assert "product" in res.explanation_for_tutor.lower()


def test_verify_linear_system():
    res = verify_solution("2*x + y = 7; x - y = 2", "linear_system", _steps(["3*x = 9", "x = 3", "y = 1", "x = 3; y = 1"]))
    assert res.status == "all_correct"


def test_leak_checker_catches_direct_and_equivalent_leaks():
    leaked1, _ = check_for_leak("The answer is x = 12.", "x = 12", "3*x - 2*x = 5 + 7")
    assert leaked1 is True

    leaked2, _ = check_for_leak("You should write 3x - 2x = 5 + 7 instead.", "x = 12", "3*x - 2*x = 5 + 7")
    assert leaked2 is True

    safe, _ = check_for_leak("Check what happens to -7 when it crosses '='.", "x = 12", "3*x - 2*x = 5 + 7")
    assert safe is False


def test_confusion_score_and_strategy_rotation_no_repeats():
    m = StudentModel(bug_type="sign_error")
    seen = [m.current_strategy]
    for _ in range(7):
        strat = m.record_turn("I don't get it", is_correct_fix=False, is_wrong_attempt=True)
        seen.append(strat)

    # First 6 confused strategies must appear in exact order without repeats
    confused_part = seen[1:7]
    assert confused_part == CONFUSED_STRATEGIES
    assert len(set(confused_part)) == len(CONFUSED_STRATEGIES)
    assert m.confusion_score > 60
    assert m.path == "confused"


def test_generators_verified_by_sympy():
    bms = generate_break_my_solution("sign_error", "equation")
    assert bms["expected_bug_line"] >= 2
    twin = generate_twin_problem("equation")
    assert "x =" in twin["expected_answer"]


def test_end_to_end_demo_students_api(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    client = TestClient(app)

    # Student A (Quick)
    up_a = client.post("/api/upload", data={"sample_name": "sample_linear.png"})
    assert up_a.status_code == 200
    d_a = up_a.json()
    conf_a = client.post("/api/confirm", json={
        "session_id": d_a["session_id"],
        **d_a["transcription"],
        "language": "en",
    })
    assert conf_a.status_code == 200
    assert conf_a.json()["debugger"]["bug_line"] == 2

    fix_a = client.post("/api/chat", json={
        "session_id": d_a["session_id"],
        "message": "3x - 2x = 5 + 7, so x = 12",
        "language": "en",
    })
    assert fix_a.status_code == 200
    assert fix_a.json()["solved"] is True
    assert fix_a.json()["debugger"]["path"] == "fast"
    assert fix_a.json()["break_my_solution"] is not None

    # Student B (Confused)
    up_b = client.post("/api/upload", data={"sample_name": "sample_linear.png"})
    d_b = up_b.json()
    client.post("/api/confirm", json={
        "session_id": d_b["session_id"],
        **d_b["transcription"],
        "language": "en",
    })
    r1 = client.post("/api/chat", json={"session_id": d_b["session_id"], "message": "I don't get it", "language": "en"})
    assert r1.json()["debugger"]["current_strategy"] == "shrink"
    r2 = client.post("/api/chat", json={"session_id": d_b["session_id"], "message": "Still confused", "language": "en"})
    assert r2.json()["debugger"]["current_strategy"] == "teach_pintu"
    assert r2.json()["debugger"]["path"] == "confused"
