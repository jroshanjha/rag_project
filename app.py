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
from fastapi import FastAPI, HTTPException
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from schema import QueryRequest, SourceChunk, QueryResponse

INDEX_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-base"

app = FastAPI(title="Free Local RAG API")

# 1. Load local embedding model & FAISS index
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
    chunk_records = pickle.load(f)

# 2. Load local Seq2Seq model & tokenizer directly for Flan-T5
tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_NAME)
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

@app.get("/")
def health_check():
    return {"status": "running", "docs": "/docs", "endpoint": "/ask"}

@app.post("/ask", response_model=QueryResponse)
def ask_rag(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    retrieved = retrieve(payload.question, payload.top_k)
    context_block = "\n\n".join([c.text for c in retrieved])

    prompt = (
        "Answer the question based only on the context below. "
        "If the answer is not in the context, say 'Not enough information in the documents.'\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {payload.question}\n"
        "Answer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = gen_model.generate(**inputs, max_new_tokens=256)
    answer_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return QueryResponse(
        answer=answer_text.strip(),
        sources=retrieved,
    )

