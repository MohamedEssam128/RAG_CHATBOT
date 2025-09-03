
# TODO: Implement vector store logic
# TODO: Insert embeddings into Postgres with pgvector
# TODO: Retrieve most similar documents given a query embedding
# vector_store.py
import requests



from app.database.connection import get_connection
from typing import List


from pgvector.psycopg2 import register_vector

EMBEDDING_API_URL = "http://127.0.0.1:8000/embeddings"  

DIM = 1024  

def init_db():
    conn = get_connection()
    register_vector(conn)  # يخلي psycopg2 يفهم نوع vector
    cur = conn.cursor()
    # Extension + الجدول + اندكس
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS documents (
            id BIGSERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding VECTOR({DIM}) NOT NULL
        );
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS documents_embedding_idx
        ON documents USING ivfflat (embedding vector_l2_ops)
        WITH (lists = 100);
    """)
    conn.commit()
    cur.close()
    conn.close()
    print("✅ DB ready (extension/table/index).")


def _embed_batch(texts: List[str]) -> List[List[float]]:
    # يستدعي سيرفر FastAPI بتاعك (BAAI/bge-m3)
    r = requests.post(EMBEDDING_API_URL, json={"input": texts}, timeout=120)
    r.raise_for_status()
    return r.json()["data"]  # list of vectors


def store_chunks(chunks: List[str], batch_size: int = 64):
    conn = get_connection()
    register_vector(conn)
    cur = conn.cursor()

    # إدخال على دفعات علشان الأداء
    total = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        vectors = _embed_batch(batch)

        for text, vec in zip(batch, vectors):
            cur.execute(
                "INSERT INTO documents (content, embedding) VALUES (%s, %s)",
                (text, vec)
            )
        total += len(batch)
        conn.commit()
        print(f"💾 inserted {total}/{len(chunks)}")

    cur.close()
    conn.close()
    print(f"✅ Stored {total} chunks.")


def search(query: str, top_k: int = 5):
    # جيب embedding للسؤال
    qvec = _embed_batch([query])[0]

    conn = get_connection()
    register_vector(conn)
    cur = conn.cursor()
    cur.execute(
        "SELECT content, (embedding <-> %s) AS distance FROM documents ORDER BY distance ASC LIMIT %s;",
        (qvec, top_k)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows
