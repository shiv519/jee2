import os
import re
import io
import base64
from datetime import datetime, timedelta

import streamlit as st
import PyPDF2

# Optional (but recommended): Google Gemini for classification
# pip install google-generativeai
try:
    import google.generativeai as genai
    GEMINI_ENABLED = True
except Exception:
    GEMINI_ENABLED = False

# -----------------------------
# Configuration
# -----------------------------
APP_TITLE = "JEE CBT – Question Analyzer & Practice"
CATEGORIES = ["Mathematics", "Physics", "Chemistry"]
LEGEND = {
    "not_visited": ("⬜", "Not Visited"),
    "not_answered": ("🟥", "Not Answered"),
    "answered": ("🟩", "Answered"),
    "marked": ("🟪", "Marked for Review"),
    "answered_marked": ("🟪✓", "Answered & Marked"),
}

# -----------------------------
# Gemini setup (classification)
# -----------------------------
@st.cache_resource(show_spinner=False)
def _get_gemini_model():
    """Return a configured Gemini model if GOOGLE_API_KEY is set."""
    if not GEMINI_ENABLED:
        return None
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        genai.configure(api_key=api_key)
        # flash is fast & cheap; pro is stronger. Allow override via env.
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        model = genai.GenerativeModel(model_name)
        # Dry run
        _ = model
        return model
    except Exception:
        return None

GEMINI_MODEL = _get_gemini_model()

# -----------------------------
# PDF utilities
# -----------------------------

def read_pdf_text(uploaded_file) -> str:
    """Extract raw text from a PDF using PyPDF2 safely."""
    reader = PyPDF2.PdfReader(uploaded_file)
    chunks = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        chunks.append(t)
    return "\n".join(chunks)

# -----------------------------
# Question parsing & detection
# -----------------------------

QUESTION_START_RE = re.compile(
    r"""
    ^\s*(?:
        (?:Q(?:ues)?(?:tion)?\s*[-.:#]?)\s*|     # Q, Ques, Question prefixes
        (?:Section\s+[A-Z]\s*[-.:])\s*|         # Section headers sometimes mark blocks
        ()
    )
    (\d{1,3})\s*[).:-]?\s+                      # Number 1..3 digits
    |^\s*(\d{1,3})\s*[).:-]\s+                  # Or just 1) 2. 3:
    """,
    re.IGNORECASE | re.VERBOSE,
)

OPTION_RE = re.compile(r"^\s*(?:\(?([A-Da-d])\)?[).]|[A-Da-d][).])\s+(.*)")

# Phrases that strongly indicate non-question content
NON_QUESTION_PHRASES = [
    "answer key", "solutions", "solution:", "explanation", "marks scheme",
    "key answers", "sol.", "ans.", "instructions", "read the following",
]

QUESTION_LINGO = [
    "what", "which", "how many", "calculate", "determine", "find",
    "prove", "show that", "ratio", "value of", "solve", "approximate",
]

def looks_like_question(line: str) -> bool:
    """Heuristic to decide if a line begins a question (JEE style)."""
    s = (line or "").strip()
    if len(s) < 12:
        return False

    low = s.lower()
    if any(p in low for p in NON_QUESTION_PHRASES):
        return False

    # Starts with a recognized question numbering scheme
    if QUESTION_START_RE.search(s):
        return True

    # Contains interrogative / problem verbs and at least one mathy token
    if any(tok in low for tok in QUESTION_LINGO):
        # avoid pure statement headers
        if not re.match(r"^section\s+[a-z]", low):
            return True

    return False


def smart_split_questions(raw_text: str):
    """Split PDF text into structured questions.

    Strategy:
    1) Normalize whitespace.
    2) Split on likely question starts (regex with lookahead), but keep numbers.
    3) Within each block, extract options; keep the stem as text.
    """
    # Normalize hyphenation and whitespace
    text = re.sub(r"\u00ad", "", raw_text)  # soft hyphen
    text = re.sub(r"-\n", "", text)  # de-hyphenate line-break splits
    text = re.sub(r"\s+\n", "\n", text)

    # Build lines and mark indices where a question likely starts
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    blocks = []
    current = []

    for ln in lines:
        if looks_like_question(ln):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            current.append(ln)
        else:
            current.append(ln)
    if current:
        blocks.append("\n".join(current).strip())

    questions = []
    qnum = 1

    for blk in blocks:
        # If block starts with an explicit number, capture it
        m = re.match(r"^(?:Q(?:ues)?(?:tion)?\s*[-.:#]?\s*)?(\d{1,3})[).:-]?\s+(.*)", blk, re.IGNORECASE | re.DOTALL)
        stem = blk
        if m:
            try:
                qnum = int(m.group(1))
            except Exception:
                pass
            stem = m.group(2).strip()

        # Extract options (A-D). If options appear mid-block, pull them out
        options = []
        remaining_lines = []
        for line in stem.splitlines():
            mo = OPTION_RE.match(line)
            if mo:
                options.append(mo.group(2).strip())
            else:
                remaining_lines.append(line)
        stem_text = "\n".join(remaining_lines).strip()

        # Avoid capturing explicit answer keys blocks
        lower_blk = blk.lower()
        if any(p in lower_blk for p in NON_QUESTION_PHRASES):
            continue

        # Ignore silly tiny blocks
        if len(stem_text) < 20:
            continue

        questions.append({
            "number": str(qnum),
            "text": stem_text,
            "subject": None,
            "options": options[:4] if options else [],
            "answer": None,
            "marked": False,
        })
        qnum += 1

    return questions

# -----------------------------
# Classification
# -----------------------------

def classify_subject(text: str) -> str | None:
    """Classify a question into one of the CATEGORIES using Gemini if available.
    Falls back to simple keyword heuristics if Gemini is not configured.
    """
    # Try Gemini
    if GEMINI_MODEL is not None:
        try:
            prompt = (
                "You are a classifier for Indian JEE (Main/Advanced) multiple-choice questions. "
                "Given a question, respond with exactly one label from this list: Mathematics, Physics, Chemistry.\n\n"
                f"Question:\n{text[:2000]}\n\nLabel:"
            )
            rsp = GEMINI_MODEL.generate_content(prompt)
            raw = (rsp.text or "").strip()
            for lbl in CATEGORIES:
                if lbl.lower() in raw.lower():
                    return lbl
        except Exception:
            pass

    # Heuristic fallback
    s = text.lower()
    math_kw = ["integral", "limit", "differenti", "matrix", "vector", "probabil", "algebra", "geometry", "sequence", "trigon", "calculus", "lcm", "hcf"]
    phy_kw = ["velocity", "force", "charge", "current", "magnetic", "electric", "optics", "thermo", "quantum", "projectile", "lens", "mirror", "friction", "work", "power", "energy"]
    che_kw = ["mole", "molar", "organic", "ester", "alkane", "alkene", "benzene", "equilibrium", "kinetics", "pH", "acid", "base", "salt", "titration", "stoichiometry", "periodic", "s-block", "p-block", "d-block"]

    m = sum(k in s for k in math_kw)
    p = sum(k in s for k in phy_kw)
    c = sum(k in s for k in che_kw)
    if max(m, p, c) == 0:
        return None
    return ["Mathematics", "Physics", "Chemistry"][ [m, p, c].index(max(m, p, c)) ]

# -----------------------------
# UI helpers – emulate JEE CBT look
# -----------------------------

def inject_css():
    st.markdown(
        """
        <style>
        /* Overall layout */
        .main .block-container { padding-top: 0.5rem; }
        
        /* Top bar */
        .topbar { display:flex; justify-content:space-between; align-items:center; padding:10px 16px; background:#0f172a; color:#fff; border-radius:8px; margin-bottom:12px; }
        .topbar .title { font-weight:700; }
        .topbar .timer { font-family:monospace; font-size:18px; background:#1e293b; padding:6px 10px; border-radius:6px; }
        .legend { display:flex; gap:12px; font-size:13px; }
        .legend span { display:flex; align-items:center; gap:6px; background:#f1f5f9; padding:4px 8px; border-radius:999px; }

        /* Two-pane layout */
        .pane { background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:12px; }
        
        /* Palette buttons (question numbers) */
        .qbtn { width: 48px; height: 36px; margin: 5px; border-radius: 6px; border: 1px solid #cbd5e1; background:#fff; font-weight:600; }
        .qbtn.visited { border-color:#94a3b8; }
        .qbtn.not_answered { background:#fee2e2; }
        .qbtn.answered { background:#dcfce7; }
        .qbtn.marked { background:#f3e8ff; }
        .qbtn.answered_marked { background:#e9d5ff; }

        /* Option radio mimic */
        .option-card { border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px; margin-bottom:8px; }
        
        /* Control buttons */
        .ctl { display:flex; gap:8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def palette_status(qnum: str, visited: set, answered: dict, marked: set):
    if qnum in marked and answered.get(qnum) is not None:
        return "answered_marked"
    if qnum in marked:
        return "marked"
    if answered.get(qnum) is not None:
        return "answered"
    if qnum in visited:
        return "not_answered"
    return "not_visited"

# -----------------------------
# Main app
# -----------------------------

def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    inject_css()

    # Session state
    if "questions" not in st.session_state:
        st.session_state.questions = []
    if "current_idx" not in st.session_state:
        st.session_state.current_idx = 0
    if "answers" not in st.session_state:
        st.session_state.answers = {}
    if "visited" not in st.session_state:
        st.session_state.visited = set()
    if "marked" not in st.session_state:
        st.session_state.marked = set()
    if "start_time" not in st.session_state:
        st.session_state.start_time = datetime.now()
    if "duration_min" not in st.session_state:
        st.session_state.duration_min = 180  # 3 hours default like JEE

    # Top bar
    remaining = max(timedelta(0), (st.session_state.start_time + timedelta(minutes=st.session_state.duration_min)) - datetime.now())
    h, rem = divmod(int(remaining.total_seconds()), 3600)
    m, s = divmod(rem, 60)
    with st.container():
        st.markdown(
            f"<div class='topbar'><div class='title'>{APP_TITLE}</div>"
            f"<div class='legend'>" +
            "".join([f"<span>{icon} {label}</span>" for icon, label in LEGEND.values()]) +
            f"</div><div class='timer'>{h:02d}:{m:02d}:{s:02d}</div></div>",
            unsafe_allow_html=True,
        )

    st.write("")

    # Upload + preview
    with st.expander("Upload PDF (Questions Paper)", expanded=(not st.session_state.questions)):
        up = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
        if up is not None:
            raw_text = read_pdf_text(up)
            qs = smart_split_questions(raw_text)
            # Classify subjects
            for q in qs:
                q["subject"] = classify_subject(q["text"]) or "Unknown"
                # Ensure options present (JEE always has 4 for single-correct); fabricate if missing
                if not q.get("options"):
                    stem = q["text"]
                    q["options"] = [f"Option {c} (fabricated) for Q{q['number']}" for c in ["A","B","C","D"]]
            st.session_state.questions = qs
            st.session_state.answers = {q["number"]: None for q in qs}
            st.session_state.visited = set()
            st.session_state.marked = set()
            st.session_state.current_idx = 0
            st.rerun()

    if not st.session_state.questions:
        st.info("Upload a PDF to get started. The app will detect questions more accurately and classify them using Gemini if configured.")
        return

    # Subject filter row (like JEE tabs)
    subjects = ["All"] + sorted({q.get("subject") or "Unknown" for q in st.session_state.questions})
    cols = st.columns(len(subjects))
    if "subject_filter" not in st.session_state:
        st.session_state.subject_filter = "All"
    for i, subj in enumerate(subjects):
        if cols[i].button(subj, key=f"subj_{subj}"):
            st.session_state.subject_filter = subj
            # jump to first question of that subject
            if subj == "All":
                st.session_state.current_idx = 0
            else:
                for idx, q in enumerate(st.session_state.questions):
                    if q.get("subject") == subj:
                        st.session_state.current_idx = idx
                        break
            st.rerun()

    # Apply subject filter to palette (view only; indices still on full list)
    filtered_indices = [i for i, q in enumerate(st.session_state.questions)
                        if st.session_state.subject_filter == "All" or q.get("subject") == st.session_state.subject_filter]

    left, right = st.columns([1, 3], gap="small")

    with left:
        st.markdown("<div class='pane'>", unsafe_allow_html=True)
        st.subheader("Question Palette")
        palette_cols = 5
        rows = (len(filtered_indices) + palette_cols - 1) // palette_cols
        for r in range(rows):
            cols = st.columns(palette_cols)
            for c in range(palette_cols):
                pos = r * palette_cols + c
                if pos >= len(filtered_indices):
                    continue
                idx = filtered_indices[pos]
                q = st.session_state.questions[idx]
                qn = q["number"]
                status = palette_status(qn, st.session_state.visited, st.session_state.answers, st.session_state.marked)
                label = qn
                if cols[c].button(label, key=f"goto_{idx}"):
                    st.session_state.current_idx = idx
                    st.session_state.visited.add(qn)
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Summary"):
            total = len(st.session_state.questions)
            answered = sum(1 for v in st.session_state.answers.values() if v is not None)
            marked = len(st.session_state.marked)
            not_answered = total - answered
            st.write(f"Total: {total} | Answered: {answered} | Not Answered: {not_answered} | Marked: {marked}")
            if st.button("Submit Test"):
                st.session_state.submitted = True
                st.rerun()

    with right:
        st.markdown("<div class='pane'>", unsafe_allow_html=True)
        idx = st.session_state.current_idx
        q = st.session_state.questions[idx]
        qn = q["number"]
        st.session_state.visited.add(qn)

        st.markdown(f"### Question {qn}")
        if q.get("subject"):
            st.caption(f"Subject: {q['subject']}")
        st.write(q["text"])  # stem

        # Options (single correct) – radio
        current = st.session_state.answers.get(qn)
        choice = st.radio(
            "Select an option:",
            options=list(range(len(q["options"]))),
            format_func=lambda i: f"{chr(65+i)}. {q['options'][i]}",
            index=current if current is not None else 0,
            key=f"radio_{idx}",
        )

        # Controls like JEE: Save & Next, Clear Response, Mark for Review & Next
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.6, 1])
        if c1.button("Save & Next"):
            st.session_state.answers[qn] = choice
            if idx < len(st.session_state.questions) - 1:
                st.session_state.current_idx = idx + 1
            st.rerun()
        if c2.button("Clear Response"):
            st.session_state.answers[qn] = None
            st.rerun()
        is_marked = qn in st.session_state.marked
        mark_label = "Unmark" if is_marked else "Mark for Review"
        if c3.button(f"{mark_label} & Next"):
            if is_marked:
                st.session_state.marked.remove(qn)
            else:
                st.session_state.marked.add(qn)
            if idx < len(st.session_state.questions) - 1:
                st.session_state.current_idx = idx + 1
            st.rerun()
        if c4.button("Next ➜"):
            if idx < len(st.session_state.questions) - 1:
                st.session_state.current_idx = idx + 1
                st.rerun()
        if st.button("⟵ Previous", use_container_width=True):
            if idx > 0:
                st.session_state.current_idx = idx - 1
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    # Submission view
    if st.session_state.get("submitted"):
        st.divider()
        st.header("Submission Summary")
        data = []
        for q in st.session_state.questions:
            qn = q["number"]
            sel = st.session_state.answers.get(qn)
            data.append({
                "Q#": qn,
                "Subject": q.get("subject") or "",
                "Selected": chr(65+sel) if sel is not None else "—",
                "Marked": "Yes" if qn in st.session_state.marked else "No",
            })
        st.dataframe(data, hide_index=True)
        st.success("Responses captured. (Scoring requires official answers.)")


if __name__ == "__main__":
    main()
