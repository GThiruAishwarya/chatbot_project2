import os
import requests
import streamlit as st
import speech_recognition as sr
from io import BytesIO

# ---------- Backend URL ----------
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000/api")

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬", layout="wide")
st.title("💬 FAQ Chatbot")
st.caption("FAISS + Gemini • 🎤 Voice • 🔊 TTS • 🌍 Multilingual")

# ---------- Session State ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "lang" not in st.session_state:
    st.session_state.lang = "en"

# ---------- Language Dropdown ----------
lang_map = {
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
}
selected = st.selectbox("🌍 Choose language", list(lang_map.keys()))
st.session_state.lang = lang_map[selected]

# ---------- Load Persistent Chat History (once) ----------
def load_history_from_backend():
    try:
        resp = requests.get(f"{BACKEND_URL}/history", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return []

if not st.session_state.messages:
    history = load_history_from_backend()
    for msg in history:
        st.session_state.messages.append({"role": "user", "content": msg["user"]})
        st.session_state.messages.append({"role": "assistant", "content": msg["bot"]})

# ---------- Speech-to-Text ----------
def record_and_transcribe():
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("🎙️ Speak now...")
            audio = r.listen(source)
        # Use selected language for STT
        return r.recognize_google(audio, language=st.session_state.lang)
    except sr.UnknownValueError:
        st.error("Sorry, I couldn't understand your voice.")
        return ""
    except Exception as e:
        st.error(f"Speech recognition error: {e}")
        return ""

# ---------- Text-to-Speech ----------
def play_tts(text):
    try:
        resp = requests.get(
            f"{BACKEND_URL}/speak",
            params={"text": text, "lang": st.session_state.lang},
            timeout=30,
        )
        resp.raise_for_status()
        st.audio(BytesIO(resp.content), format="audio/mp3")
    except Exception as e:
        st.error(f"TTS error: {e}")

# ---------- Chat UI ----------
# Use enumerate to get a unique index for each message
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg.get("role", "assistant")):
        st.markdown(msg["content"])
        if msg.get("role") == "assistant":
            # Add Listen button for all assistant messages with a unique key
            if st.button("🔊 Listen", key=f"listen_{i}"):
                play_tts(msg["content"])

col1, col2 = st.columns([3, 1])
with col1:
    typed = st.chat_input("Ask about our products, policies, and services…")
with col2:
    mic_clicked = st.button("🎙️ Speak", use_container_width=True)

# Process voice input if mic is clicked
if mic_clicked:
    voice_text = record_and_transcribe()
    if voice_text:
        st.session_state.messages.append({"role": "user", "content": voice_text})
        st.rerun()  # Use st.rerun()

# Process text input
if typed:
    st.session_state.messages.append({"role": "user", "content": typed})
    st.rerun()  # Use st.rerun()

# Process the latest message
# This block is only executed when a new user message has been added
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_query = st.session_state.messages[-1]["content"]

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"query": user_query, "language": st.session_state.lang},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data.get("answer", "Sorry, I couldn't find an answer.")
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.rerun()  # Use st.rerun()
            except requests.RequestException as e:
                st.error(f"Backend error: {e}")
                st.session_state.messages.append({"role": "assistant", "content": "Sorry, an error occurred. Please try again."})
                st.rerun()  # Use st.rerun()