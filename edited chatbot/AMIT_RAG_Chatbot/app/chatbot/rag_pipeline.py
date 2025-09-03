import google.generativeai as genai
import numpy as np
import json
from AMIT_RAG_Chatbot.ingest.ingest import load_docs, chunk_text
from sentence_transformers import SentenceTransformer

import sys, os

# نضيف الروت بتاع المشروع للـ sys.path عشان يشوف ingest.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(PROJECT_ROOT)

# بعد كده نقدر نستورد ingest
from AMIT_RAG_Chatbot.ingest.ingest import load_docs, chunk_text
# إعداد Gemini
genai.configure(api_key="AIzaSyC_UdIXBoUN2wQiFvkqad8RrMw10sDfXZs")
embedding_model = SentenceTransformer("BAAI/bge-m3")

def embed_text(text):
    emb = embedding_model.encode(text)
    return emb.tolist()
llm = genai.GenerativeModel("gemini-1.5-flash")

DATA_FILE = "vector_store.txt"

# --- Step 1: Build / Load Vector Store ---
def embed_text(text):
    resp = genai.embed_content(model=embedding_model, content=text)
    return resp["embedding"]

def build_vector_store():
    docs = load_docs()
    chunks = []
    for doc in docs:
        for ch in chunk_text(doc, 300):
            chunks.append(ch)

    vector_store = []
    for ch in chunks:
        emb = embed_text(ch)
        vector_store.append({"chunk": ch, "embedding": emb})

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(vector_store, f, ensure_ascii=False, indent=2)

    return vector_store

def load_vector_store():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        return build_vector_store()

vector_store = load_vector_store()

# --- Step 2: Retrieval ---
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query, top_k=2):
    q_emb = embed_text(query)
    sims = [cosine_sim(q_emb, item["embedding"]) for item in vector_store]
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [vector_store[i]["chunk"] for i in top_idx]

# --- Step 3: Chatbot ---
from app.prompting import build_prompt 

USER_MEMORY = {}

def rag_chatbot(user_id, question):
    # Check if the user is telling their name
    if "my name is" in question.lower():
        name = question.split("is")[-1].strip()
        USER_MEMORY[user_id] = {"name": name}
        return f"Okay, {name}.\nFinal Answer: Okay, {name}."

    # Retrieve context from docs
    context = "\n".join(retrieve(question, top_k=3))
    # If asking about their name
    if "what is my name" in question.lower() and user_id in USER_MEMORY:
        name = USER_MEMORY[user_id]["name"]
        return f"Your name is {name}.\nFinal Answer: Your name is {name}."

    # Build prompt normally
    prompt = build_prompt(question, context)
    response = llm.generate_content(prompt)
    return response.text