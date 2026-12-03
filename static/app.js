/* Maths Debugger Frontend (vanilla JS, no build step) */

const state = {
  lang: "en",
  i18n: {},
  sessionId: null,
  transcription: null,
  editing: false,
  demoMode: null, // null | "student_a" | "student_b"
  demoScripts: null,
  demoReplyIdx: 0,
  bmsSelectedLine: null,
  lastTutorTime: Date.now(),
};

const el = (id) => document.getElementById(id);

async function init() {
  try {
    const [i18nRes, demoRes] = await Promise.all([
      fetch("/api/i18n"),
      fetch("/api/demo-scripts"),
    ]);
    state.i18n = await i18nRes.json();
    state.demoScripts = await demoRes.json();
  } catch (err) {
    showError("Failed to load app configuration.");
  }

  // Language buttons
  document.querySelectorAll(".lang-btn[data-lang]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".lang-btn[data-lang]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.lang = btn.dataset.lang;
      applyI18n();
    });
  });

  el("sim-quick-btn").addEventListener("click", () => runUploadedSim("quick"));
  el("sim-confused-btn").addEventListener("click", () => runUploadedSim("confused"));

  el("photo-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) startUpload({ file });
  });

  el("demo-a-btn").addEventListener("click", () => startDemo("student_a"));
  el("demo-b-btn").addEventListener("click", () => startDemo("student_b"));
  el("retake-btn").addEventListener("click", resetWorkspace);
  el("edit-toggle-btn").addEventListener("click", () => {
    state.editing = !state.editing;
    renderSteps();
  });
  el("confirm-btn").addEventListener("click", confirmSteps);
  el("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = el("chat-input").value.trim();
    if (msg) {
      el("chat-input").value = "";
      sendChat(msg);
    }
  });
  el("ask-answer-btn").addEventListener("click", () => {
    sendChat("Just tell me the answer");
  });
  el("play-next-btn").addEventListener("click", playNextDemoReply);
  el("bms-submit-btn").addEventListener("click", submitBreakMySolution);
  el("twin-submit-btn").addEventListener("click", submitTwinAnswer);

  applyI18n();
}

function applyI18n() {
  const t = state.i18n[state.lang] || {};
  const map = {
    "ui-app-title": t.app_title,
    "ui-subtitle": t.subtitle,
    "ui-upload-title": t.upload_title,
    "ui-upload-hint": t.upload_hint,
    "retake-btn": t.retake_btn,
    "edit-toggle-btn": t.edit_btn,
    "confirm-btn": t.confirm_btn,
    "demo-a-btn": t.demo_student_a,
    "demo-b-btn": t.demo_student_b,
    "play-next-btn": t.play_next_step,
    "ui-debugger-title": t.debugger_title,
    "ui-bug-line-label": t.bug_line_label,
    "ui-bug-type-label": t.bug_type_label,
    "ui-confusion-label": t.confusion_label,
    "ui-path-label": t.path_label,
    "send-btn": t.send_btn,
    "ask-answer-btn": t.ask_answer_btn,
    "ui-bms-title": t.bms_title,
    "ui-bms-hint": t.bms_hint,
    "ui-twin-title": t.twin_title,
  };
  for (const [id, text] of Object.entries(map)) {
    if (text && el(id)) el(id).textContent = text;
  }
  if (t.input_placeholder) el("chat-input").placeholder = t.input_placeholder;
}

function showError(msg) {
  const b = el("error-banner");
  b.textContent = msg;
  b.classList.remove("hidden");
}

function clearError() {
  el("error-banner").classList.add("hidden");
}

function resetWorkspace() {
  clearError();
  state.sessionId = null;
  state.transcription = null;
  state.editing = false;
  state.demoMode = null;
  state.demoReplyIdx = 0;
  state.uploadedSimMode = null;
  state.uploadedSimIdx = 0;
  el("workspace").classList.add("hidden");
  el("retake-btn").classList.add("hidden");
  el("chat-card").classList.add("hidden");
  el("debugger-card").classList.add("hidden");
  el("post-solve-area").classList.add("hidden");
  el("bug-highlight").classList.add("hidden");
  el("chat-messages").innerHTML = "";
}

async function startDemo(studentKey) {
  resetWorkspace();
  state.demoMode = studentKey;
  state.demoReplyIdx = 0;
  await startUpload({ sampleName: state.demoScripts.sample_file });
}

async function startUpload({ file = null, sampleName = null }) {
  clearError();
  const fd = new FormData();
  if (file) fd.append("file", file);
  if (sampleName) fd.append("sample_name", sampleName);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "Could not read photo.");
      return;
    }
    state.sessionId = data.session_id;
    state.transcription = data.transcription;
    el("preview-img").src = data.image_url;
    el("question-badge").textContent = data.transcription.question_human;
    el("workspace").classList.remove("hidden");
    el("retake-btn").classList.remove("hidden");
    renderSteps();

    if (state.demoMode) {
      // Auto-confirm in Demo Mode so the reviewer immediately sees the flow
      await confirmSteps();
    }
  } catch (err) {
    showError("Network error while uploading photo.");
  }
}

function renderSteps(debuggerSnap = null) {
  const container = el("steps-list");
  container.innerHTML = "";
  const steps = state.transcription?.steps || [];

  steps.forEach((step, idx) => {
    const row = document.createElement("div");
    row.className = "step-row";
    if (step.confidence < 0.75) row.classList.add("low-conf");
    if (debuggerSnap?.good_lines?.includes(step.line_no)) row.classList.add("good");
    if (debuggerSnap?.bug_line === step.line_no) row.classList.add("bug");

    const num = document.createElement("span");
    num.className = "step-num";
    num.textContent = `${step.line_no}.`;
    row.appendChild(num);

    if (state.editing) {
      const inp = document.createElement("input");
      inp.className = "step-input";
      inp.value = step.human_text;
      inp.addEventListener("input", (e) => {
        steps[idx].human_text = e.target.value;
        steps[idx].sympy_expr = e.target.value.replace(/(\d)([a-zA-Z])/g, "$1*$2");
      });
      row.appendChild(inp);
    } else {
      const txt = document.createElement("span");
      txt.className = "step-text";
      txt.textContent = step.human_text;
      row.appendChild(txt);
    }

    const badge = document.createElement("span");
    badge.className = "conf-badge" + (step.confidence < 0.75 ? " low" : "");
    badge.textContent = step.confidence < 0.75 ? "Check read" : `${Math.round(step.confidence * 100)}%`;
    row.appendChild(badge);

    container.appendChild(row);
  });
}

async function confirmSteps() {
  clearError();
  state.editing = false;
  const payload = {
    session_id: state.sessionId,
    question_human: state.transcription.question_human,
    question_sympy: state.transcription.question_sympy,
    problem_type: state.transcription.problem_type,
    steps: state.transcription.steps,
    language: state.lang,
  };

  const res = await fetch("/api/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    showError(data.detail || "Verification failed.");
    return;
  }

  el("chat-card").classList.remove("hidden");
  // Show Live Debugger Panel only in Demo Mode for reviewers; keep Student View clean after deploy
  if (state.demoMode) {
    el("debugger-card").classList.remove("hidden");
  } else {
    el("debugger-card").classList.add("hidden");
  }
  el("chat-messages").innerHTML = "";

  appendMessage("tutor", data.reply, null, data.debugger.current_strategy);
  updateDebugger(data.debugger);
  renderSteps(data.debugger);
  highlightBugOnPhoto(data.debugger.bug_line);

  if (state.demoMode) {
    el("demo-script-bar").classList.remove("hidden");
    el("demo-script-label").textContent = state.demoScripts[state.demoMode].name;
    el("play-next-btn").disabled = false;
  } else {
    el("demo-script-bar").classList.add("hidden");
  }
}

function highlightBugOnPhoto(bugLine) {
  const box = el("bug-highlight");
  if (!bugLine || !state.transcription) {
    box.classList.add("hidden");
    return;
  }
  const step = state.transcription.steps.find((s) => s.line_no === bugLine);
  const yPct = step?.y_pct ?? (20 + bugLine * 18);
  box.style.top = `${yPct}%`;
  box.classList.remove("hidden");
}

function appendMessage(role, text, svg = null, strategy = null) {
  const div = document.createElement("div");
  div.className = "msg " + (strategy === "teach_pintu" && role === "tutor" ? "pintu" : role);
  div.textContent = text;
  if (svg) {
    const svgWrap = document.createElement("div");
    svgWrap.className = "msg-svg";
    svgWrap.innerHTML = svg;
    div.appendChild(svgWrap);
  }
  const box = el("chat-messages");
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  state.lastTutorTime = Date.now();
}

async function sendChat(message) {
  appendMessage("student", message);
  const elapsedSec = (Date.now() - state.lastTutorTime) / 1000;

  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      message,
      response_time_sec: elapsedSec,
      language: state.lang,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    showError(data.detail || "Chat error.");
    return;
  }

  appendMessage("tutor", data.reply, data.svg, data.debugger.current_strategy);
  updateDebugger(data.debugger);

  if (data.solved) {
    renderPostSolve(data);
  }
}

async function playNextDemoReply() {
  if (state.demoMode) {
    const script = state.demoScripts[state.demoMode];
    if (state.demoReplyIdx < script.replies.length) {
      const msg = script.replies[state.demoReplyIdx];
      state.demoReplyIdx += 1;
      await sendChat(msg);
    }
    if (state.demoReplyIdx >= script.replies.length) {
      el("play-next-btn").disabled = true;
    }
    return;
  }
  if (state.uploadedSimMode) {
    await runUploadedSim(state.uploadedSimMode);
  }
}

async function runUploadedSim(mode) {
  if (!state.sessionId) return;
  if (state.uploadedSimMode !== mode) {
    state.uploadedSimMode = mode;
    state.uploadedSimIdx = 0;
  }
  const totalSteps = mode === "quick" ? 1 : 3;
  const res = await fetch("/api/simulate-step", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      mode,
      step_index: state.uploadedSimIdx,
      language: state.lang,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    showError(data.detail || "Simulation error.");
    return;
  }
  state.uploadedSimIdx += 1;
  appendMessage("student", data.student_message);
  appendMessage("tutor", data.tutor.reply, data.tutor.svg, data.tutor.debugger.current_strategy);
  updateDebugger(data.tutor.debugger);

  // Show the same purple scripted-reply bar for both Quick Path and Confused Path
  el("demo-script-bar").classList.remove("hidden");
  const label = mode === "quick" ? "Quick Path" : "Confused Path";
  el("demo-script-label").textContent = `${label} (Step ${Math.min(state.uploadedSimIdx, totalSteps)}/${totalSteps})`;
  el("play-next-btn").disabled = Boolean(data.done);

  if (data.tutor.solved) {
    renderPostSolve(data.tutor);
  }
}

function updateDebugger(dbg) {
  el("dbg-mode").textContent = dbg.verification_mode;
  el("dbg-bug-line").textContent = dbg.bug_line ? `Line ${dbg.bug_line}` : "None";
  el("dbg-bug-type").textContent = dbg.bug_type || "—";
  el("dbg-confusion").textContent = `${dbg.confusion_score} / 100`;
  el("dbg-path").textContent = dbg.path;

  // Render strategies list
  const ul = el("dbg-strategies");
  ul.innerHTML = "";
  dbg.strategies_tried.forEach((s) => {
    const li = document.createElement("li");
    const status = s.worked === true ? " (worked)" : s.worked === false ? " (switched)" : " (active)";
    li.textContent = `${s.strategy} @ ${s.confusion_at_start}${status}`;
    ul.appendChild(li);
  });

  // Render confusion sparkline SVG
  const svg = el("confusion-chart");
  const hist = dbg.confusion_history || [0];
  const w = 280, h = 64, pad = 6;
  const pts = hist.map((val, i) => {
    const x = hist.length === 1 ? w / 2 : pad + (i / (hist.length - 1)) * (w - 2 * pad);
    const y = h - pad - (val / 100) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  svg.innerHTML = `
    <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${pts.join(" ")}" />
    ${pts.map((p) => {
      const [cx, cy] = p.split(",");
      return `<circle cx="${cx}" cy="${cy}" r="3.5" fill="#7c3aed" />`;
    }).join("")}
  `;
}

function renderPostSolve(data) {
  el("post-solve-area").classList.remove("hidden");

  if (data.session_summary) {
    const s = data.session_summary;
    const bugLabel = (s.bug_type || "error").replace(/_/g, " ");
    el("summary-card").innerHTML = `
      <h3>Session Summary</h3>
      <p><strong>What you fixed:</strong> ${bugLabel}</p>
      ${data.misconception_summary ? `<p><strong>Key takeaway:</strong> ${data.misconception_summary}</p>` : ""}
    `;
  }

  if (data.break_my_solution) {
    el("bms-problem").textContent = data.break_my_solution.problem_human;
    const stepsDiv = el("bms-steps");
    stepsDiv.innerHTML = "";
    state.bmsSelectedLine = null;
    data.break_my_solution.steps.forEach((st) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bms-step-btn";
      btn.textContent = `${st.line_no})  ${st.human_text}`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".bms-step-btn").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        state.bmsSelectedLine = st.line_no;
      });
      stepsDiv.appendChild(btn);
    });
  }

  if (data.twin_problem) {
    el("twin-problem").textContent = data.twin_problem.problem_human;
  }
}

async function submitBreakMySolution() {
  if (!state.bmsSelectedLine) {
    el("bms-feedback").textContent = "Please tap one of the lines above first.";
    return;
  }
  const res = await fetch("/api/break-my-solution", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      guessed_line: state.bmsSelectedLine,
      explanation: el("bms-explanation").value.trim(),
      language: state.lang,
    }),
  });
  const data = await res.json();
  el("bms-feedback").textContent = data.message;
}

async function submitTwinAnswer() {
  const ans = el("twin-input").value.trim();
  if (!ans) return;
  const res = await fetch("/api/twin-answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      answer: ans,
      language: state.lang,
    }),
  });
  const data = await res.json();
  el("twin-feedback").textContent = data.message;
}

document.addEventListener("DOMContentLoaded", init);
