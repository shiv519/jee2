import os
import re
import time
import requests
import streamlit as st
import google.generativeai as genai
from PyPDF2 import PdfReader

# -----------------------------
# AI Detection Functions
# -----------------------------

def gemini_detect(text):
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"Extract exam questions with options (A, B, C, D) from the text below:\n\n{text}"
    response = model.generate_content(prompt)
    return response.text


def groq_detect(text):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": "llama3-70b-8192",
        "messages": [{"role": "user", "content": f"Extract exam questions with options (A, B, C, D) from:\n{text}"}]
    }
    r = requests.post(url, headers=headers, json=payload)
    if r.status_code == 200:
        return r.json()["choices"][0]["message"]["content"]
    return None


def hf_detect(text):
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        return None
    url = "https://api-inference.huggingface.co/models/mistralai/Mixtral-8x7B-Instruct-v0.1"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {"inputs": f"Extract exam questions with options (A, B, C, D) from:\n{text}"}
    r = requests.post(url, headers=headers, json=payload)
    if r.status_code == 200:
        out = r.json()
        if isinstance(out, list) and "generated_text" in out[0]:
            return out[0]["generated_text"]
    return None


def regex_detect(text):
    questions = re.findall(r"(\d+\. .*?(?:A\).+?B\).+?C\).+?D\).+?)", text, re.DOTALL)
    return "\n\n".join(questions) if questions else "No questions found."


def detect_questions(text):
    try:
        if os.getenv("GOOGLE_API_KEY"):
            return gemini_detect(text)
    except Exception:
        st.warning("Gemini failed, trying fallback...")
    try:
        if os.getenv("GROQ_API_KEY"):
            return groq_detect(text)
    except Exception:
        st.warning("Groq failed, trying fallback...")
    try:
        if os.getenv("HF_API_KEY"):
            return hf_detect(text)
    except Exception:
        st.warning("Hugging Face failed, using regex...")
    return regex_detect(text)

# -----------------------------
# Parse Questions into Structure
# -----------------------------

def parse_questions(raw_text):
    pattern = r"(\d+)\. (.*?)A\)(.*?)B\)(.*?)C\)(.*?)D\)(.*?)(?=\n\d+\.|$)"
    matches = re.findall(pattern, raw_text, re.DOTALL)
    questions = []
    for m in matches:
        qnum, qtext, a, b, c, d, _ = m
        questions.append({
            "num": int(qnum),
            "text": qtext.strip(),
            "options": {
                "A": a.strip(),
                "B": b.strip(),
                "C": c.strip(),
                "D": d.strip()
            },
            "answer": [],
            "marked": False
        })
    return questions

# -----------------------------
# Streamlit App
# -----------------------------

st.set_page_config(page_title="JEE CBT App", layout="wide")
st.title("📝 JEE CBT Practice Platform")

if "questions" not in st.session_state:
    st.session_state.questions = []
    st.session_state.current_q = 0
    st.session_state.start_time = None
    st.session_state.duration = 3 * 60 * 60  # 3 hours in seconds
    st.session_state.submitted = False

uploaded_file = st.file_uploader("Upload a Question Paper (PDF)", type="pdf")

if uploaded_file and not st.session_state.questions:
    reader = PdfReader(uploaded_file)
    text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())

    raw_questions = detect_questions(text)
    st.session_state.questions = parse_questions(raw_questions)
    st.session_state.start_time = time.time()

# Timer
if st.session_state.start_time and not st.session_state.submitted:
    elapsed = int(time.time() - st.session_state.start_time)
    remaining = st.session_state.duration - elapsed
    if remaining <= 0:
        st.session_state.submitted = True
    else:
        hrs, rem = divmod(remaining, 3600)
        mins, secs = divmod(rem, 60)
        st.sidebar.info(f"⏳ Time Remaining: {hrs:02d}:{mins:02d}:{secs:02d}")

if st.session_state.questions and not st.session_state.submitted:
    q = st.session_state.questions[st.session_state.current_q]

    st.subheader(f"Question {q['num']}")
    st.write(q["text"])

    # Options as checkboxes
    selected = []
    for key, val in q["options"].items():
        if st.checkbox(f"{key}) {val}", key=f"q{q['num']}_{key}"):
            selected.append(key)
    q["answer"] = selected

    # Navigation buttons
    cols = st.columns([1, 1, 1, 4])
    with cols[0]:
        if st.button("⬅ Prev") and st.session_state.current_q > 0:
            st.session_state.current_q -= 1
    with cols[1]:
        if st.button("➡ Next") and st.session_state.current_q < len(st.session_state.questions) - 1:
            st.session_state.current_q += 1
    with cols[2]:
        if st.button("⚑ Mark for Review"):
            q["marked"] = not q["marked"]

    # Palette
    st.sidebar.title("📌 Question Palette")
    for i, ques in enumerate(st.session_state.questions):
        label = f"{ques['num']}"
        if ques["answer"]:
            label += " ✅"
        if ques["marked"]:
            label += " ⚑"
        if st.sidebar.button(label, key=f"nav_{i}"):
            st.session_state.current_q = i

    # Submit button
    if st.sidebar.button("Submit Test"):
        st.session_state.submitted = True

if st.session_state.submitted:
    answered = sum(1 for q in st.session_state.questions if q["answer"])
    st.success(f"✅ Test Submitted! You answered {answered}/{len(st.session_state.questions)} questions.")
