# Maths Debugger — Seekho AI Intern (Stage 1)

**Problem & Idea:** Class 10 students who get a maths question wrong rarely need a full textbook solution—they need to see the exact line where *their* thinking broke, like a teacher circling one step in a notebook. **Maths Debugger** treats a student's handwritten attempt like buggy code: a vision LLM transcribes each line into SymPy-parsable form, a deterministic **SymPy** symbolic engine finds the first invalid transition (never trusting an LLM to judge maths), and an adaptive Socratic tutor creates cognitive conflict without ever leaking the answer.

- **Demo Video (4:45 min):** https://drive.google.com/file/d/1nz3GVzsQMxFwMoUlE96wFc0drP34t_cM/view?usp=sharing

---

## Setup & Run (Local, One Command After Setup)

```bash
git clone <your-repo-url>
cd Seekho
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your LLM_API_KEY (or set LLM_PROVIDER=mock to test offline)

uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

Run tests:
```bash
pytest -v
```

---

## Approach

1. **Symbolic Verification instead of LLM Maths Judgement:** LLMs are used only for reading handwriting (`transcribe.py`) and speaking like a warm teacher (`tutor.py`). **SymPy** (`verify.py`) deterministically checks whether each consecutive step preserves the solution set (for equations, quadratics, and linear systems) or algebraic equivalence (for simplifications). Valid alternative methods are automatically accepted.
2. **Cognitive Conflict (Teaching Move 1):** Instead of stating the error, the tutor circles the bug line on the photo and generates a concrete **counter-test** by plugging the student's own result back into the original equation to reveal the mismatch.
3. **Rule-Based Confusion Score (0–100):** `student_model.py` computes a transparent score from hints used, wrong re-attempts, `"I don't get it"` signals, repeated bug types, and reply hesitation.
4. **Adaptive Strategy Switching:**
   - **Fast Path** (fixes within 1–2 nudges): Crisp feedback, then **Break My Solution** (a SymPy-verified worked solution with one hidden bug to spot) + a SymPy-verified **Twin Problem**.
   - **Confused Path** (2+ failed attempts or confusion signals): Rotates without repeating through `shrink` → `teach_pintu` (role-reversal where the student teaches a clumsy classmate) → `analogy` (Indian context) → `visual` (SVG balance scale) → `prerequisite` → `encourage_reset`.
5. **Leak Guard (`leak_check.py`):** Every tutor reply is checked with regex + SymPy equivalence against the hidden corrected line and final answer before reaching the student (up to 2 retries, then a safe generic nudge).
6. **5 Languages:** Supports **English**, **Hindi (हिन्दी)**, **Kannada (ಕನ್ನಡ)**, **Hinglish**, and **Telugu (తెలుగు)** via a single `i18n.py` dictionary and language-aware tutor prompts.
7. **Trade-offs:** In-memory session dict (fast and zero-setup for prototype, not persistent across server restarts); `httpx` REST adapter keeps dependencies light.

---

## Two-Student Demo

Both demo buttons load the **same** Class 10 question (`3x - 7 = 2x + 5`, with a realistic sign error on Line 2) and send scripted student replies through the **real** backend:
- **Student A (Quick):** Reacts to the counter-test, fixes Line 2, unlocks **Break My Solution** and the **Twin Problem**.
- **Student B (Confused):** Sends `"I don't get it"` / wrong attempts; the **Live Debugger Panel** visibly tracks the rising confusion score and strategy switches (`counter_test` → `shrink` → `teach_pintu`) before Student B succeeds.
- You can also run **Quick Path** or **Confused Path** directly on any newly uploaded photo.

---

## Known Limitations & Next Steps

- **Symbolic Scope:** SymPy verification covers Class 10 algebra (linear equations, quadratics, pairs of linear equations, simplifications). Word problems and geometry fall back to an LLM-based check (`problem_type == "word_or_geometry"`).
- **Next Steps:** Persist sessions in SQLite/Redis, add voice input for Hindi/regional languages, and support multi-line geometry proof rubrics.

---

## Credits

- **Open-Source Libraries:** FastAPI, Uvicorn, SymPy, Pillow, Pydantic, httpx, python-dotenv, pytest.
- **AI Tools:** Built with Antigravity coding assistant; vision/chat powered by configurable LLM provider (Gemini / OpenAI / Anthropic).
