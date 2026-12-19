import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from schema import (
    QueryRequest , SourceChunk , QueryResponse
 )

load_dotenv()

INDEX_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

app = FastAPI(title="RAG API")

embed_model = SentenceTransformer(EMBED_MODEL_NAME)
index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
    chunk_records = pickle.load(f)

llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))



def retrieve(query: str, top_k: int) -> list[SourceChunk]:
    q_vec = embed_model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")
    scores, indices = index.search(q_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            record = chunk_records[idx]
            results.append(
                SourceChunk(
                    source=record["source"],
                    score=round(float(score), 4),
                    text=record["text"],
                )
            )
    return results
@app.post("/ask", response_model=QueryResponse)
def ask_rag(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    retrieved = retrieve(payload.question, payload.top_k)
    context_block = "\n\n---\n\n".join(
        [f"[Source: {c.source}]\n{c.text}" for c in retrieved]
    )
    system_prompt = (
        "You are a precise assistant. Answer the user's question using ONLY "
        "the provided context. If the answer is not in the context, say "
        "'I do not have enough information in the provided documents.'"
    )
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {payload.question}"
    completion = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return QueryResponse(
        answer=completion.choices[0].message.content,
        sources=retrieved,
    )
