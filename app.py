import os
import json
import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

INDEX_PATH = "index.faiss"
META_PATH = "metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.35

app = FastAPI(title="DocuSense RAG API")
model = SentenceTransformer(MODEL_NAME)

index = None
metadata = []


def load_store():
    global index, metadata
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)


load_store()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4


@app.post("/query")
def query_docs(req: QueryRequest):
    if index is None or not metadata:
        raise HTTPException(status_code=400, detail="Index not found. Run ingest.py first.")

    q_emb = model.encode([req.question], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype="float32")
    scores, indices = index.search(q_emb, req.top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or float(score) < SIMILARITY_THRESHOLD:
            continue
        item = metadata[idx]
        results.append({
            "score": round(float(score), 4),
            "source": item["source"],
            "page": item["page"],
            "text": item["text"],
        })

    if not results:
        return {
            "answer": "Not found in the indexed documents.",
            "citations": [],
            "grounded": False,
        }

    # Build a grounded context payload ready to pass to any local/API LLM
    context_blocks = [
        f"[{r['source']} - p.{r['page']}] {r['text']}" for r in results
    ]
    return {
        "context": "\n\n".join(context_blocks),
        "citations": [{"source": r["source"], "page": r["page"], "score": r["score"]} for r in results],
        "grounded": True,
    }
