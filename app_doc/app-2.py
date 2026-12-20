# import json
# import os
# import pickle
# import shutil
# from threading import Lock

# import faiss
# import numpy as np
# from fastapi import FastAPI, File, HTTPException, UploadFile
# from fastapi.responses import StreamingResponse
# from huggingface_hub import hf_hub_download
# from llama_cpp import Llama
# from pydantic import BaseModel
# from sentence_transformers import CrossEncoder, SentenceTransformer

# from ingest import DATA_DIR, EMBED_MODEL_NAME, INDEX_DIR, build_index

# RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# GGUF_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
# GGUF_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

# app = FastAPI(title="Fast GGUF Streaming Local RAG API")
# index_lock = Lock()
# gen_lock = Lock()

# # 1. Load Bi-Encoder & Cross-Encoder
# embed_model = SentenceTransformer(EMBED_MODEL_NAME)
# reranker = CrossEncoder(RERANK_MODEL_NAME)

# # 2. Load or initialize FAISS index
# index_path = os.path.join(INDEX_DIR, "index.faiss")
# chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

# if os.path.exists(index_path) and os.path.exists(chunks_path):
#     index = faiss.read_index(index_path)
#     with open(chunks_path, "rb") as f:
#         chunk_records = pickle.load(f)
# else:
#     index, chunk_records = build_index(embed_model)

# # 3. Download & Load Quantized GGUF LLM for Fast CPU Inference
# model_path = hf_hub_download(repo_id=GGUF_REPO_ID, filename=GGUF_FILENAME)
# llm = Llama(
#     model_path=model_path,
#     n_ctx=2048,
#     n_threads=max(1, (os.cpu_count() or 4) // 2),
#     verbose=False,
# )


# class QueryRequest(BaseModel):
#     question: str
#     top_k: int = 3
#     fetch_k: int = 15


# def retrieve_and_rerank(query: str, fetch_k: int, top_k: int) -> list[dict]:
#     with index_lock:
#         if index is None or index.ntotal == 0:
#             return []
#         q_vec = embed_model.encode([query], normalize_embeddings=True)
#         q_vec = np.array(q_vec, dtype="float32")
#         k = min(fetch_k, index.ntotal)
#         scores, indices = index.search(q_vec, k)

#         candidates = []
#         pairs = []
#         for score, idx in zip(scores[0], indices[0]):
#             if idx != -1:
#                 record = chunk_records[idx]
#                 candidates.append((record, float(score)))
#                 pairs.append((query, record["text"]))

#     if not candidates:
#         return []

#     rerank_scores = reranker.predict(pairs)
#     ranked = sorted(
#         zip(candidates, rerank_scores),
#         key=lambda x: x[1],
#         reverse=True,
#     )[:top_k]

#     return [
#         {
#             "source": record["source"],
#             "faiss_score": round(f_score, 4),
#             "rerank_score": round(float(r_score), 4),
#             "text": record["text"],
#         }
#         for (record, f_score), r_score in ranked
#     ]


# @app.get("/")
# def health_check():
#     return {
#         "status": "running",
#         "backend": "llama.cpp (GGUF Q4_K_M)",
#         "indexed_chunks": len(chunk_records) if chunk_records else 0,
#     }


# @app.post("/upload")
# async def upload_documents(files: list[UploadFile] = File(...)):
#     global index, chunk_records
#     os.makedirs(DATA_DIR, exist_ok=True)
#     saved_files = []

#     for file in files:
#         if not file.filename or not file.filename.lower().endswith((".pdf", ".txt")):
#             raise HTTPException(
#                 status_code=400,
#                 detail=f"Unsupported file type: {file.filename}. Only .pdf and .txt are allowed.",
#             )
#         dest_path = os.path.join(DATA_DIR, os.path.basename(file.filename))
#         with open(dest_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)
#         saved_files.append(file.filename)

#     with index_lock:
#         new_index, new_records = build_index(embed_model)
#         index = new_index
#         chunk_records = new_records

#     return {
#         "uploaded": saved_files,
#         "total_chunks": len(chunk_records),
#     }


# @app.post("/ask/stream")
# def ask_rag_stream(payload: QueryRequest):
#     if not payload.question.strip():
#         raise HTTPException(status_code=400, detail="Question cannot be empty.")

#     top_chunks = retrieve_and_rerank(
#         query=payload.question,
#         fetch_k=max(payload.fetch_k, payload.top_k),
#         top_k=payload.top_k,
#     )

#     if not top_chunks:
#         def empty_stream():
#             msg = "No indexed documents found. Please upload a PDF or TXT file in the sidebar first."
#             yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
#             yield f"data: {json.dumps({'type': 'sources', 'content': []})}\n\n"

#         return StreamingResponse(empty_stream(), media_type="text/event-stream")

#     context_block = "\n\n---\n\n".join(
#         [f"[Source: {c['source']}]\n{c['text']}" for c in top_chunks]
#     )

#     messages = [
#         {
#             "role": "system",
#             "content": (
#                 "You are a precise document assistant. Answer the question using ONLY "
#                 "the provided context. If the answer is not present in the context, "
#                 "respond with: 'I do not have enough information in the provided documents.'"
#             ),
#         },
#         {
#             "role": "user",
#             "content": f"Context:\n{context_block}\n\nQuestion: {payload.question}",
#         },
#     ]

#     def event_generator():
#         with gen_lock:
#             stream = llm.create_chat_completion(
#                 messages=messages,
#                 max_tokens=250,
#                 temperature=0.1,
#                 stream=True,
#             )
#             for chunk in stream:
#                 delta = chunk["choices"][0].get("delta", {})
#                 token = delta.get("content", "")
#                 if token:
#                     yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

#         yield f"data: {json.dumps({'type': 'sources', 'content': top_chunks})}\n\n"

#     return StreamingResponse(event_generator(), media_type="text/event-stream")
 
 
# Version - 2 
import json
import os
import pickle
import shutil
from threading import Lock, Thread

import faiss
import numpy as np
import torch
torch.set_num_threads(os.cpu_count() or 4)
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from ingest import DATA_DIR, EMBED_MODEL_NAME, INDEX_DIR, build_index

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
#LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

app = FastAPI(title="Streaming Local RAG API")
index_lock = Lock()
gen_lock = Lock()

# 1. Load Bi-Encoder & Cross-Encoder
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL_NAME)

# 2. Load or initialize FAISS index
index_path = os.path.join(INDEX_DIR, "index.faiss")
chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

if os.path.exists(index_path) and os.path.exists(chunks_path):
    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunk_records = pickle.load(f)
else:
    index, chunk_records = build_index(embed_model)

# 3. Load Qwen2.5-1.5B-Instruct
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    torch_dtype=dtype,
).to(device)
llm_model.eval()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    fetch_k: int = 15

def retrieve_and_rerank(query: str, fetch_k: int, top_k: int) -> list[dict]:
    with index_lock:
        if index is None or index.ntotal == 0:
            return []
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

    rerank_scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return [
        {
            "source": record["source"],
            "faiss_score": round(f_score, 4),
            "rerank_score": round(float(r_score), 4),
            "text": record["text"],
        }
        for (record, f_score), r_score in ranked
    ]

@app.get("/")
def health_check():
    return {
        "status": "running",
        "device": device,
        "indexed_chunks": len(chunk_records) if chunk_records else 0,
    }

@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    global index, chunk_records
    os.makedirs(DATA_DIR, exist_ok=True)
    saved_files = []

    for file in files:
        if not file.filename or not file.filename.lower().endswith((".pdf", ".txt")):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file.filename}. Only .pdf and .txt are allowed.",
            )
        dest_path = os.path.join(DATA_DIR, os.path.basename(file.filename))
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(file.filename)

    with index_lock:
        new_index, new_records = build_index(embed_model)
        index = new_index
        chunk_records = new_records

    return {
        "uploaded": saved_files,
        "total_chunks": len(chunk_records),
    }

@app.post("/ask/stream")
def ask_rag_stream(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    top_chunks = retrieve_and_rerank(
        query=payload.question,
        fetch_k=max(payload.fetch_k, payload.top_k),
        top_k=payload.top_k,
    )

    if not top_chunks:
        def empty_stream():
            msg = "No indexed documents found. Please upload a PDF or TXT file in the sidebar first."
            yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'sources', 'content': []})}\n\n"

        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    context_block = "\n\n---\n\n".join(
        [f"[Source: {c['source']}]\n{c['text']}" for c in top_chunks]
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

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    # generation_kwargs = dict(
    #     **model_inputs,
    #     streamer=streamer,
    #     # max_new_tokens=350,
    #     max_new_tokens = 150,
    #     # temperature=0.2,
    #     #do_sample=True,
    #     do_sample=False
    # )
    # Inside ask_rag_stream()
    generation_kwargs = dict(
        **model_inputs,
        streamer=streamer,
        max_new_tokens=150,
        do_sample=False,
    )

    def run_generation():
        with gen_lock, torch.no_grad():
            llm_model.generate(**generation_kwargs)

    def event_generator():
        thread = Thread(target=run_generation)
        thread.start()

        for text_token in streamer:
            if text_token:
                yield f"data: {json.dumps({'type': 'token', 'content': text_token})}\n\n"

        thread.join()
        yield f"data: {json.dumps({'type': 'sources', 'content': top_chunks})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Version - 3 
# (Pure Transformers + CPU Speedups + Thread Safety)

import json
import os
import pickle
import shutil
from threading import Lock, Thread

import faiss
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from schema import ChatTurn, QueryRequest , QueryResponse, SourceChunk

from ingest import DATA_DIR, EMBED_MODEL_NAME, INDEX_DIR, build_index

# Maximize CPU thread utilization for faster local inference
torch.set_num_threads(os.cpu_count() or 4)

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
#LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

app = FastAPI(title="Production Conversational RAG API")
index_lock = Lock()
gen_lock = Lock()

# 1. Load Bi-Encoder & Cross-Encoder
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL_NAME)

# 2. Load or initialize FAISS index
index_path = os.path.join(INDEX_DIR, "index.faiss")
chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

if os.path.exists(index_path) and os.path.exists(chunks_path):
    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunk_records = pickle.load(f)
else:
    index, chunk_records = build_index(embed_model)

# 3. Load Qwen2.5-1.5B-Instruct
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    torch_dtype=dtype,
).to(device)
llm_model.eval()

def rewrite_standalone_query(question: str, history: list[ChatTurn]) -> str:
    """Rewrites follow-up questions into standalone search queries using recent history."""
    if not history:
        return question

    recent_turns = history[-4:]  # Keep last 2 user-assistant exchanges
    history_text = "\n".join(
        [f"{t.role.capitalize()}: {t.content}" for t in recent_turns]
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's latest question into a standalone search query "
                "using the conversation history for context. Return ONLY the rewritten "
                "question with no explanation."
            ),
        },
        {
            "role": "user",
            "content": f"History:\n{history_text}\n\nLatest Question: {question}",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt], return_tensors="pt").to(device)

    with gen_lock, torch.no_grad():
        out_ids = llm_model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )

    rewritten = tokenizer.decode(
        out_ids[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
    ).strip()
    return rewritten or question


def retrieve_and_rerank(query: str, fetch_k: int, top_k: int) -> list[dict]:
    with index_lock:
        if index is None or index.ntotal == 0:
            return []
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

    rerank_scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return [
        {
            "source": record["source"],
            "faiss_score": round(f_score, 4),
            "rerank_score": round(float(r_score), 4),
            "text": record["text"],
        }
        for (record, f_score), r_score in ranked
    ]


@app.get("/")
def health_check():
    with index_lock:
        total_chunks = len(chunk_records)
    return {
        "status": "running",
        "device": device,
        "model": LLM_MODEL_NAME,
        "total_chunks": total_chunks,
    }


@app.get("/documents")
def list_documents():
    os.makedirs(DATA_DIR, exist_ok=True)
    files = sorted(
        [f for f in os.listdir(DATA_DIR) if f.lower().endswith((".pdf", ".txt"))]
    )
    with index_lock:
        total_chunks = len(chunk_records)
    return {"documents": files, "total_chunks": total_chunks}


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    global index, chunk_records
    os.makedirs(DATA_DIR, exist_ok=True)
    saved_files = []

    for file in files:
        if not file.filename or not file.filename.lower().endswith((".pdf", ".txt")):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file.filename}. Only .pdf and .txt allowed.",
            )
        dest_path = os.path.join(DATA_DIR, os.path.basename(file.filename))
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_files.append(file.filename)

    with index_lock:
        new_index, new_records = build_index(embed_model)
        index = new_index
        chunk_records = new_records

    return {"uploaded": saved_files, "total_chunks": len(chunk_records)}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    global index, chunk_records
    safe_name = os.path.basename(filename)
    target_path = os.path.join(DATA_DIR, safe_name)

    if not os.path.exists(target_path):
        raise HTTPException(status_code=404, detail="Document not found.")

    os.remove(target_path)

    with index_lock:
        new_index, new_records = build_index(embed_model)
        index = new_index
        chunk_records = new_records

    return {"deleted": safe_name, "total_chunks": len(chunk_records)}


@app.post("/ask/stream")
def ask_rag_stream(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    standalone_query = rewrite_standalone_query(payload.question, payload.history)
    top_chunks = retrieve_and_rerank(
        query=standalone_query,
        fetch_k=max(payload.fetch_k, payload.top_k),
        top_k=payload.top_k,
    )

    if not top_chunks:
        def empty_stream():
            msg = "No indexed documents found. Please upload a PDF or TXT file in the sidebar first."
            yield f"data: {json.dumps({'type': 'meta', 'standalone_query': standalone_query, 'sources': []})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"

        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    context_block = "\n\n---\n\n".join(
        [f"[Source: {c['source']}]\n{c['text']}" for c in top_chunks]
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
            "content": f"Context:\n{context_block}\n\nQuestion: {standalone_query}",
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([prompt_text], return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    generation_kwargs = dict(
        **model_inputs,
        streamer=streamer,
        max_new_tokens=200,
        do_sample=False,
    )

    def run_generation():
        with gen_lock, torch.no_grad():
            llm_model.generate(**generation_kwargs)

    def event_generator():
        yield f"data: {json.dumps({'type': 'meta', 'standalone_query': standalone_query, 'sources': top_chunks})}\n\n"
        thread = Thread(target=run_generation)
        thread.start()

        for text_token in streamer:
            if text_token:
                yield f"data: {json.dumps({'type': 'token', 'content': text_token})}\n\n"

        thread.join()

    return StreamingResponse(event_generator(), media_type="text/event-stream")
