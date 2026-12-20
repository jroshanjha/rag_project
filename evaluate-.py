# evaluate.py (Automated Retrieval Benchmark)

import math
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import EMBED_MODEL_NAME, INDEX_DIR

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Replace with domain-specific test cases matching your uploaded documents
EVAL_DATASET = [
    {
        "query": "What is the refund policy for annual subscriptions?",
        "expected_keyword": "refund",
    },
    {
        "query": "How do I configure authentication tokens?",
        "expected_keyword": "token",
    },
    {
        "query": "What are the system requirements for installation?",
        "expected_keyword": "requirements",
    },
    {
        "query": "How can I reset my password if I forget it?",
        "expected_keyword": "password",
    },
    {
        "query": "What is the process for requesting a feature enhancement?",
        "expected_keyword": "feature",
    },
    # Education / medial / healthcare domain examples
    {
        "query": "What are the prerequisites for enrolling in the online course?",
        "expected_keyword": "prerequisites",
    },
    {
        "query": "How do I schedule a telemedicine appointment with my doctor?",
        "expected_keyword": "appointment",
    },
    {
        "query": "What is the recommended dosage for the prescribed medication?",
        "expected_keyword": "dosage",
    },
    {
        "query": "How can I access my medical records online?",
        "expected_keyword": "records",
    },
    {
        "query": "What are the eligibility criteria for applying to the scholarship program?",
        "expected_keyword": "eligibility",
    },
]

def compute_recall_at_k(relevances: list[int], k: int) -> float:
    return 1.0 if sum(relevances[:k]) > 0 else 0.0

def compute_ndcg_at_k(relevances: list[int], total_relevant_in_corpus: int, k: int) -> float:
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))
    ideal_hits = min(total_relevant_in_corpus, k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0

def run_benchmark(k: int = 3, fetch_k: int = 15):
    index_path = os.path.join(INDEX_DIR, "index.faiss")
    chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        print("No FAISS index found. Upload documents via the UI or run 'python ingest.py' first.")
        return

    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    reranker = CrossEncoder(RERANK_MODEL_NAME)

    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunk_records = pickle.load(f)

    if index.ntotal == 0:
        print("FAISS index is empty.")
        return

    faiss_recalls, faiss_ndcgs = [], []
    rerank_recalls, rerank_ndcgs = [], []

    for item in EVAL_DATASET:
        query = item["query"]
        kw = item["expected_keyword"].lower()

        total_relevant = sum(1 for c in chunk_records if kw in c["text"].lower())

        q_vec = np.array(
            embed_model.encode([query], normalize_embeddings=True), dtype="float32"
        )
        _, indices = index.search(q_vec, min(fetch_k, index.ntotal))
        candidates = [chunk_records[i] for i in indices[0] if i != -1]

        # 1. FAISS-only relevance vector
        faiss_rel = [1 if kw in c["text"].lower() else 0 for c in candidates]
        faiss_recalls.append(compute_recall_at_k(faiss_rel, k))
        faiss_ndcgs.append(compute_ndcg_at_k(faiss_rel, total_relevant, k))

        # 2. Cross-Encoder re-ranked relevance vector
        scores = reranker.predict([(query, c["text"]) for c in candidates])
        reranked = [
            c for c, _ in sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        ]
        rerank_rel = [1 if kw in c["text"].lower() else 0 for c in reranked]
        rerank_recalls.append(compute_recall_at_k(rerank_rel, k))
        rerank_ndcgs.append(compute_ndcg_at_k(rerank_rel, total_relevant, k))

    print(f"\n=== Retrieval Benchmark (K={k}, Fetch_K={fetch_k}) ===")
    print(f"FAISS-Only   -> Recall@{k}: {np.mean(faiss_recalls):.4f} | NDCG@{k}: {np.mean(faiss_ndcgs):.4f}")
    print(f"CrossEncoder -> Recall@{k}: {np.mean(rerank_recalls):.4f} | NDCG@{k}: {np.mean(rerank_ndcgs):.4f}\n")

if __name__ == "__main__":
    run_benchmark(k=3, fetch_k=15)
