# import os
# import pickle
# import faiss
# import numpy as np
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from sentence_transformers import SentenceTransformer
# from transformers import pipeline
# from schema import (
#     QueryRequest , SourceChunk , QueryResponse
#  )

# INDEX_DIR = "vectorstore"
# EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
# GEN_MODEL_NAME = "google/flan-t5-base"

# app = FastAPI(title="Free Local RAG API")

# # 1. Load local embedding model & FAISS index
# embed_model = SentenceTransformer(EMBED_MODEL_NAME)
# index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
# with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
#     chunk_records = pickle.load(f)

# # 2. Load local Hugging Face Transformers generation model
# generator = pipeline(
#    # "text2text-generation",
#    "text-generation",
#     model=GEN_MODEL_NAME,
#     max_new_tokens=256,
# )

# # ['any-to-any', 'audio-classification', 'automatic-speech-recognition', 
# #  'decision', 'depth-estimation', 'document-question-answering', 
# #  'feature-extraction', 'fill-mask', 'image-classification', 
# #  'image-feature-extraction', 'image-segmentation', 'image-text-to-text', 
# #  'keypoint-matching', 'mask-generation', 'ner', 'object-detection', 
# #  'sentiment-analysis', 'table-question-answering', 
# #  'text-classification', 'text-generation', 'text-to-audio', 

# #  'text-to-speech', 'token-classification', 'video-classification', 
# #  'zero-shot-audio-classification', 'zero-shot-classification', 
# #  'zero-shot-image-classification', 'zero-shot-object-detection']

# def retrieve(query: str, top_k: int) -> list[SourceChunk]:
#     q_vec = embed_model.encode([query], normalize_embeddings=True)
#     q_vec = np.array(q_vec, dtype="float32")
#     scores, indices = index.search(q_vec, top_k)

#     results = []
#     for score, idx in zip(scores[0], indices[0]):
#         if idx != -1:
#             record = chunk_records[idx]
#             results.append(
#                 SourceChunk(
#                     source=record["source"],
#                     score=round(float(score), 4),
#                     text=record["text"],
#                 )
#             )
#     return results

# @app.get("/")
# def read_root():
#     return {"status": "ok", "docs": "/docs"}
# @app.post("/ask", response_model=QueryResponse)
# def ask_rag(payload: QueryRequest):
#     if not payload.question.strip():
#         raise HTTPException(status_code=400, detail="Question cannot be empty.")

#     retrieved = retrieve(payload.question, payload.top_k)
#     context_block = "\n\n".join([c.text for c in retrieved])

#     prompt = (
#         "Answer the question based only on the context below. "
#         "If the answer is not in the context, say 'Not enough information in the documents.'\n\n"
#         f"Context:\n{context_block}\n\n"
#         f"Question: {payload.question}\n"
#         "Answer:"
#     )
#     output = generator(prompt)[0]["generated_text"]
#     return QueryResponse(
#         answer=output.strip(),
#         sources=retrieved,
#     )
    

import os
import pickle
import faiss
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from schema import QueryRequest, SourceChunk, QueryResponse

INDEX_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

app = FastAPI(title="Production Local RAG API")

# 1. Load Bi-Encoder, Cross-Encoder, and FAISS index
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL_NAME)
index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
    chunk_records = pickle.load(f)

# 2. Load Qwen2.5-1.5B-Instruct
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    torch_dtype=dtype,
).to(device)
llm_model.eval()


def retrieve_and_rerank(query: str, fetch_k: int, top_k: int) -> list[SourceChunk]:
    # Stage 1: Fast FAISS Retrieval
    q_vec = embed_model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")
    k = min(fetch_k, index.ntotal)
    scores, indices = index.search(q_vec, k)

    candidates = []
    pairs = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            record = chunk_records[idx]
            candidates.append((record, float(score)))
            pairs.append((query, record["text"]))

    if not candidates:
        return []

    # Stage 2: Cross-Encoder Re-Ranking
    rerank_scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    results = []
    for (record, f_score), r_score in ranked:
        results.append(
            SourceChunk(
                source=record["source"],
                faiss_score=round(f_score, 4),
                rerank_score=round(float(r_score), 4),
                text=record["text"],
            )
        )
    return results


@app.get("/")
def health_check():
    return {
        "status": "running",
        "device": device,
        "docs": "/docs",
        "endpoint": "/ask",
    }


@app.post("/ask", response_model=QueryResponse)
def ask_rag(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    top_chunks = retrieve_and_rerank(
        query=payload.question,
        fetch_k=max(payload.fetch_k, payload.top_k),
        top_k=payload.top_k,
    )

    context_block = "\n\n---\n\n".join(
        [f"[Source: {c.source}]\n{c.text}" for c in top_chunks]
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise document assistant. Answer the question using ONLY "
                "the provided context. If the answer is not present in the context, "
                "respond with: 'I do not have enough information in the provided documents.'"
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {payload.question}",
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([prompt_text], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = llm_model.generate(
            **model_inputs,
            max_new_tokens=300,
            temperature=0.2,
            do_sample=True,
        )

    # Slice off the input prompt tokens to decode only the new answer
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
    answer = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    return QueryResponse(answer=answer, sources=top_chunks)

