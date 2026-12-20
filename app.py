# (Hybrid BM25 + FAISS + RRF + Cross-Encoder + Redis + Prometheus)

import hashlib
import json
import os
import pickle
import re
import shutil
import time
from threading import Lock, Thread

import faiss
import numpy as np
import redis
import torch
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from ingest import DATA_DIR, EMBED_MODEL_NAME, INDEX_DIR, build_index

torch.set_num_threads(os.cpu_count() or 4)

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" # "Qwen/Qwen2.5-1.5B-Instruct"
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = 3600
RRF_K = 60

app = FastAPI(title="Production Hybrid Conversational RAG API")
index_lock = Lock()
gen_lock = Lock()

# --- Prometheus Metrics ---
REQUEST_COUNT = Counter(
    "rag_requests_total",
    "Total RAG stream requests",
    ["cache_status"],
)
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_seconds",
    "Latency of Hybrid BM25 + FAISS retrieval + Cross-Encoder re-ranking",
)
GENERATION_TOKENS = Counter(
    "rag_generated_tokens_total",
    "Total LLM tokens generated",
)

# --- Redis Connection ---
try:
    redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    redis_client.ping()
except Exception:
    redis_client = None

# 1. Load Bi-Encoder & Cross-Encoder
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL_NAME)


def tokenize_lexical(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_bm25_index(records: list[dict]) -> BM25Okapi | None:
    if not records:
        return None
    tokenized_corpus = [tokenize_lexical(r["text"]) for r in records]
    return BM25Okapi(tokenized_corpus)


# 2. Load or initialize FAISS & BM25 indexes
index_path = os.path.join(INDEX_DIR, "index.faiss")
chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

if os.path.exists(index_path) and os.path.exists(chunks_path):
    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunk_records = pickle.load(f)
else:
    index, chunk_records = build_index(embed_model)

bm25_index = build_bm25_index(chunk_records)

# 3. Load Qwen2.5-0.5B-Instruct
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    torch_dtype=dtype,
).to(device)
llm_model.eval()


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    top_k: int = 3
    fetch_k: int = 15


def make_cache_key(query: str, fetch_k: int, top_k: int) -> str:
    raw = f"{query.strip().lower()}|fk={fetch_k}|tk={top_k}"
    return f"rag:cache:{hashlib.sha256(raw.encode()).hexdigest()}"


def invalidate_cache():
    if redis_client:
        try:
            for key in redis_client.scan_iter("rag:cache:*"):
                redis_client.delete(key)
        except Exception:
            pass


def rewrite_standalone_query(question: str, history: list[ChatTurn]) -> str:
    if not history:
        return question

    recent_turns = history[-4:]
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


def reciprocal_rank_fusion(
    dense_indices: list[int],
    sparse_indices: list[int],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sparse_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def retrieve_and_rerank(query: str, fetch_k: int, top_k: int) -> list[dict]:
    start_time = time.perf_counter()
    with index_lock:
        if index is None or index.ntotal == 0 or not chunk_records:
            return []

        k = min(fetch_k, index.ntotal)

        # 1. Dense FAISS Search
        q_vec = embed_model.encode([query], normalize_embeddings=True)
        q_vec = np.array(q_vec, dtype="float32")
        faiss_scores, faiss_indices = index.search(q_vec, k)
        dense_map = {
            int(idx): float(score)
            for idx, score in zip(faiss_indices[0], faiss_scores[0])
            if idx != -1
        }
        dense_ranked = list(dense_map.keys())

        # 2. Sparse BM25 Search
        sparse_ranked = []
        if bm25_index is not None:
            query_tokens = tokenize_lexical(query)
            if query_tokens:
                bm25_scores = bm25_index.get_scores(query_tokens)
                top_bm25 = np.argsort(bm25_scores)[::-1][:k]
                sparse_ranked = [int(i) for i in top_bm25 if bm25_scores[i] > 0]

        # 3. Reciprocal Rank Fusion (RRF)
        fused = reciprocal_rank_fusion(dense_ranked, sparse_ranked)[:fetch_k]
        candidates = []
        pairs = []
        for idx, rrf_score in fused:
            record = chunk_records[idx]
            f_score = dense_map.get(idx, 0.0)
            candidates.append((record, f_score, rrf_score))
            pairs.append((query, record["text"]))

    if not candidates:
        return []

    # 4. Cross-Encoder Re-Ranking
    rerank_scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    RETRIEVAL_LATENCY.observe(time.perf_counter() - start_time)

    return [
        {
            "source": record["source"],
            "faiss_score": round(f_score, 4),
            "rrf_score": round(rrf_score, 4),
            "rerank_score": round(float(r_score), 4),
            "text": record["text"],
        }
        for (record, f_score, rrf_score), r_score in ranked
    ]


@app.get("/")
def health_check():
    with index_lock:
        total_chunks = len(chunk_records)
    return {
        "status": "running",
        "retrieval": "Hybrid (BM25 + FAISS + RRF + CrossEncoder)",
        "device": device,
        "redis_connected": redis_client is not None,
        "total_chunks": total_chunks,
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
    global index, chunk_records, bm25_index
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
        bm25_index = build_bm25_index(new_records)

    invalidate_cache()
    return {"uploaded": saved_files, "total_chunks": len(chunk_records)}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    global index, chunk_records, bm25_index
    safe_name = os.path.basename(filename)
    target_path = os.path.join(DATA_DIR, safe_name)

    if not os.path.exists(target_path):
        raise HTTPException(status_code=404, detail="Document not found.")

    os.remove(target_path)

    with index_lock:
        new_index, new_records = build_index(embed_model)
        index = new_index
        chunk_records = new_records
        bm25_index = build_bm25_index(new_records)

    invalidate_cache()
    return {"deleted": safe_name, "total_chunks": len(chunk_records)}


@app.post("/ask/stream")
def ask_rag_stream(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    standalone_query = rewrite_standalone_query(payload.question, payload.history)
    fetch_k = max(payload.fetch_k, payload.top_k)
    cache_key = make_cache_key(standalone_query, fetch_k, payload.top_k)

    # --- 1. Check Redis Cache ---
    if redis_client:
        try:
            cached_raw = redis_client.get(cache_key)
            if cached_raw:
                cached = json.loads(cached_raw)
                REQUEST_COUNT.labels(cache_status="hit").inc()

                def cached_stream():
                    meta = {
                        "type": "meta",
                        "standalone_query": standalone_query,
                        "sources": cached["sources"],
                        "cached": True,
                    }
                    yield f"data: {json.dumps(meta)}\n\n"
                    yield f"data: {json.dumps({'type': 'token', 'content': cached['answer']})}\n\n"

                return StreamingResponse(cached_stream(), media_type="text/event-stream")
        except Exception:
            pass

    REQUEST_COUNT.labels(cache_status="miss").inc()

    # --- 2. Retrieve & Re-Rank ---
    top_chunks = retrieve_and_rerank(
        query=standalone_query,
        fetch_k=fetch_k,
        top_k=payload.top_k,
    )

    if not top_chunks:
        def empty_stream():
            msg = "No indexed documents found. Please upload a PDF or TXT file in the sidebar first."
            meta = {
                "type": "meta",
                "standalone_query": standalone_query,
                "sources": [],
                "cached": False,
            }
            yield f"data: {json.dumps(meta)}\n\n"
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
        max_new_tokens=250,
        do_sample=False,
    )
    def run_generation():
        with gen_lock, torch.no_grad():
            llm_model.generate(**generation_kwargs)

    def event_generator():
        meta = {
            "type": "meta",
            "standalone_query": standalone_query,
            "sources": top_chunks,
            "cached": False,
        }
        yield f"data: {json.dumps(meta)}\n\n"

        thread = Thread(target=run_generation)
        thread.start()

        collected_tokens = []
        for text_token in streamer:
            if text_token:
                collected_tokens.append(text_token)
                GENERATION_TOKENS.inc()
                yield f"data: {json.dumps({'type': 'token', 'content': text_token})}\n\n"
        thread.join()
        if redis_client and collected_tokens:
            try:
                cache_payload = json.dumps(
                    {"answer": "".join(collected_tokens), "sources": top_chunks}
                )
                redis_client.setex(cache_key, CACHE_TTL_SECONDS, cache_payload)
            except Exception:
                pass
    return StreamingResponse(event_generator(), media_type="text/event-stream")
