import os
import sqlite3
import numpy as np
import faiss
import logging
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
#from googletrans import Translator
from deep_translator import GoogleTranslator
from gtts import gTTS

# ------------------ Load environment variables ------------------
load_dotenv()

# ------------------ Logging setup ------------------
logging.basicConfig(level=logging.INFO)

# ------------------ Global variables ------------------
DB_PATH = "faq.db"
CHAT_HISTORY_DB = "chat_history.db"

model = None
faiss_index = None
faq_data = []
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# LangChain memory initialization
memory = ConversationBufferMemory()

# Translator
translator = GoogleTranslator()

# Thresholds
DIRECT_MATCH_THRESHOLD = 0.75
TOP_K_FAQS = 5

# Fallback message for out-of-scope questions
FALLBACK_RESPONSE = (
    "I am a customer support bot and can only answer questions related "
    "to our products, policies, and services."
)

# ------------------ Pydantic Models ------------------
class QueryRequest(BaseModel):
    query: str
    # language code the user selected in the frontend (e.g., "en", "hi", "te")
    lang: str | None = "en"

class QueryResponse(BaseModel):
    answer: str
    source: str

# Initialize FastAPI
app = FastAPI(title="FAQ Chatbot API")

# CORS (allow Streamlit frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Helpers: Translation ------------------
def translate_text(text: str, target_lang: str = "en") -> str:
    try:
        return translator.translate(text, dest=target_lang).text
    except Exception:
        return text

def translate_to_en(text: str) -> str:
    try:
        return translator.translate(text, dest="en").text
    except Exception:
        return text

# ------------------ Database: FAQ ------------------
def get_all_faqs():
    """Fetch all FAQs from the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT question, answer FROM faqs")
    faqs = cursor.fetchall()
    conn.close()
    return faqs

# ------------------ Database: Chat History ------------------
def init_chat_history_db():
    """Initialize chat history database if it doesn't exist."""
    conn = sqlite3.connect(CHAT_HISTORY_DB)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL,
            bot TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_chat_history(user_msg, bot_msg):
    """Save a single user-bot interaction to the database."""
    conn = sqlite3.connect(CHAT_HISTORY_DB)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO history (user, bot) VALUES (?, ?)", (user_msg, bot_msg))
    conn.commit()
    conn.close()

def fetch_chat_history():
    """Retrieve the last 20 messages from chat history."""
    conn = sqlite3.connect(CHAT_HISTORY_DB)
    cursor = conn.cursor()
    cursor.execute("SELECT user, bot FROM history ORDER BY timestamp DESC LIMIT 20")
    rows = cursor.fetchall()
    conn.close()
    # Return in reverse order (oldest first)
    return [{"user": row[0], "bot": row[1]} for row in reversed(rows)]

# ------------------ FAISS Initialization ------------------
def initialize_models_and_index():
    """Initialize SentenceTransformer and FAISS index."""
    global model, faiss_index, faq_data
    logging.info("Initializing models and FAISS index...")

    # Load Hugging Face embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Load FAQs from database
    faq_data = get_all_faqs()
    questions = [faq[0] for faq in faq_data] if faq_data else ["placeholder"]
    question_embeddings = model.encode(questions)

    # Create FAISS index
    d = question_embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(d)
    faiss_index.add(np.array(question_embeddings).astype('float32'))

    logging.info("FAISS index created successfully with %d questions.", len(questions))

# ------------------ Gemini LLM Integration ------------------
async def generate_gemini_response(prompt: str) -> str:
    """Generate a response using the Gemini LLM."""
    if not GEMINI_API_KEY:
        return FALLBACK_RESPONSE

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-1.5-flash-latest:generateContent"
        f"?key={GEMINI_API_KEY}"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, json=payload, timeout=60.0)
            response.raise_for_status()
            data = response.json()

            if 'candidates' in data and data['candidates']:
                response_text = data['candidates'][0]['content']['parts'][0]['text'].strip()
                if not response_text:
                    return FALLBACK_RESPONSE
                return response_text

            return FALLBACK_RESPONSE

        except Exception as e:
            logging.error(f"Gemini API error: {e}")
            return FALLBACK_RESPONSE

# ------------------ API Endpoint: Query ------------------
@app.post("/api/query", response_model=QueryResponse)
async def query_faq(request: QueryRequest):
    """
    Process user query, return FAQ answer or LLM-generated response.
    Adds auto-translate:
      - translate incoming query -> English
      - process
      - translate final answer -> requested language (request.lang)
    """
    global memory

    if faiss_index is None or model is None:
        raise HTTPException(status_code=503, detail="Service not ready.")

    # normalize language (fallback to en)
    tgt_lang = (request.lang or "en").lower()

    # translate user query to English for matching
    user_query_raw = request.query.strip()
    user_query_en = translate_to_en(user_query_raw)
    logging.info(f"User query (raw): {user_query_raw}")
    logging.info(f"User query (en): {user_query_en}")

    # Convert query to embedding
    query_embedding = model.encode([user_query_en])
    D, I = faiss_index.search(np.array(query_embedding).astype('float32'), k=TOP_K_FAQS)

    # If there are no FAQs (edge case)
    if not faq_data:
        answer = FALLBACK_RESPONSE
        answer_out = translate_text(answer, tgt_lang)
        memory.save_context({"user": user_query_raw}, {"bot": answer_out})
        save_chat_history(user_query_raw, answer_out)
        return QueryResponse(answer=answer_out, source="No FAQs available")

    # Top match
    best_match_idx = int(I[0][0])
    distance = float(D[0][0])
    similarity_score = 1 - (distance / (distance + 1))

    best_question, best_answer = faq_data[best_match_idx]
    logging.info(f"Top match question: {best_question}")
    logging.info(f"Distance: {distance:.4f}")
    logging.info(f"Similarity score: {similarity_score:.4f}")
    logging.info(f"Threshold: {DIRECT_MATCH_THRESHOLD}")

    # If match is above threshold, return FAQ directly
    if similarity_score >= DIRECT_MATCH_THRESHOLD:
        answer_out = translate_text(best_answer, tgt_lang)
        memory.save_context({"user": user_query_raw}, {"bot": answer_out})
        save_chat_history(user_query_raw, answer_out)
        return QueryResponse(answer=answer_out, source=f"FAQ Match: '{best_question}'")

    # Otherwise, build context for RAG (English)
    context_list = [f"Q: {faq_data[idx][0]}\nA: {faq_data[idx][1]}" for idx in I[0]]
    context_str = "\n\n".join(context_list)
    previous_conversation = memory.load_memory_variables({}).get("history", "")

    prompt = (
        f"You are a helpful customer support bot. Use the provided FAQs to answer. "
        f"If the question is close to the FAQs, try to infer the correct answer. "
        f"If it is completely unrelated to products, policies, or services, "
        f"then reply with this exact sentence: '{FALLBACK_RESPONSE}'\n\n"
        f"Previous conversation:\n{previous_conversation}\n\n"
        f"Context:\n{context_str}\n\n"
        f"User: {user_query_en}"
    )

    llm_response_en = await generate_gemini_response(prompt)

    # Save both to memory and persistent DB
    answer_out = translate_text(llm_response_en, tgt_lang)
    memory.save_context({"user": user_query_raw}, {"bot": answer_out})
    save_chat_history(user_query_raw, answer_out)

    return QueryResponse(
        answer=answer_out,
        source=f"Generated by LLM with context from relevant FAQs (best match: '{best_question}')"
    )

# ------------------ API Endpoint: Chat History ------------------
@app.get("/api/history")
async def get_history():
    """Fetch the last 20 chat messages."""
    return fetch_chat_history()

# ------------------ Text-to-Speech ------------------
# ------------------ Text-to-Speech ------------------
@app.get("/api/speak")
async def speak(text: str, lang: str = "en"):
    """
    Convert text to speech and return an mp3 file.
    The frontend passes its selected language code here.
    """
    try:
        # gTTS supported language codes: https://gtts.readthedocs.io/en/latest/module.html#languages
        supported_langs = ["en", "hi", "ta", "te", "kn", "ml", "es", "fr", "de"]
        if lang not in supported_langs:
            lang = "en"  # fallback to English if unsupported

        tts = gTTS(text=text, lang=lang)
        filename = "tts_output.mp3"
        tts.save(filename)

        return FileResponse(
            filename,
            media_type="audio/mpeg",
            filename="answer.mp3"
        )
    except Exception as e:
        logging.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail="Text-to-Speech failed.")


# ------------------ Startup Event ------------------
@app.on_event("startup")
async def startup_event():
    """Initialize everything on startup."""
    init_chat_history_db()
    initialize_models_and_index()
    logging.info("Backend service is ready! 🚀")


# For local dev: uvicorn api.index:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("index:app", host="127.0.0.1", port=8000, reload=True)
