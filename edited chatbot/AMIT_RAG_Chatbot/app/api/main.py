from app.prompting import build_prompt
import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import PyPDF2


GEMINI_API_KEY = "AIzaSyC_UdIXBoUN2wQiFvkqad8RrMw10sDfXZs"
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash")

def load_documents(folder="docs"):
    docs = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs.append(f.read())
        elif file.endswith(".pdf"):
            text = ""
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            docs.append(text)
    return docs

documents = load_documents("C:\\Users\\lenovo\\Desktop\\chabot\\AMIT_RAG_Chatbot\\docs")

if not documents:
    print("⚠️ مفيش ملفات في فولدر docs")
    exit()


vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)


def retrieve(query, top_k=1):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, doc_vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    return [documents[i] for i in top_indices]


def rag_chatbot(question):
    # Retrieve relevant docs from your existing pipeline
    retrieved_docs = retrieve(question, top_k=2)  # make sure you already have retrieve()
    context = "\n".join(retrieved_docs)

    # Build bullet-point prompt
    prompt = build_prompt(question, context)

    # Generate response
    response = model.generate_content(prompt)  # Gemini API call
    return response.text

if __name__ == "__main__":
    while True:
        q = input("You: ")
        if q.lower() in ["exit", "quit"]:
            break
        answer = rag_chatbot(q)
        print("Bot:", answer)
