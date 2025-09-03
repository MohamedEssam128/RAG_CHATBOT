from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def root():
    return {"message": "Embedding service is running!"}

from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
model = SentenceTransformer(MODEL_NAME)
app = FastAPI(title="Embedding Service")

class EmbeddingRequest(BaseModel):
    input: List[str]

@app.post("/embeddings")
def get_embeddings(req: EmbeddingRequest):
    vecs = model.encode(req.input, normalize_embeddings=True)
    return {"model": MODEL_NAME, "dimensions": len(vecs[0]), "data": vecs.tolist()}
