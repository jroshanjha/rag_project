import math
import os
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import EMBED_MODEL_NAME, INDEX_DIR

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60

# Replace or extend with domain-specific test cases matching your uploaded documents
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
    # Education / medical / healthcare domain examples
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


def tokenize_lexical(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    dense_indices: list[int],
    sparse_indices: list[int],
    k: int = RRF_K,
) -> list[int]:
    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sparse_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return [idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)]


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

    if index.ntotal == 0 or not chunk_records:
        print("FAISS index is empty.")
        return

    bm25_index = BM25Okapi([tokenize_lexical(c["text"]) for c in chunk_records])

    faiss_recalls, faiss_ndcgs = [], []
    hybrid_recalls, hybrid_ndcgs = [], []
    rerank_recalls, rerank_ndcgs = [], []
    evaluated_queries = 0

    for item in EVAL_DATASET:
        query = item["query"]
        kw = item["expected_keyword"].lower()

        total_relevant = sum(1 for c in chunk_records if kw in c["text"].lower())
        if total_relevant == 0:
            # Skip queries whose ground-truth keyword does not appear in the currently indexed docs
            continue

        evaluated_queries += 1
        search_k = min(fetch_k, index.ntotal)

        # 1. FAISS-Only retrieval
        q_vec = np.array(
            embed_model.encode([query], normalize_embeddings=True), dtype="float32"
        )
        _, indices = index.search(q_vec, search_k)
        dense_indices = [int(i) for i in indices[0] if i != -1]
        dense_candidates = [chunk_records[i] for i in dense_indices]

        faiss_rel = [1 if kw in c["text"].lower() else 0 for c in dense_candidates]
        faiss_recalls.append(compute_recall_at_k(faiss_rel, k))
        faiss_ndcgs.append(compute_ndcg_at_k(faiss_rel, total_relevant, k))

        # 2. Hybrid Retrieval (BM25 + FAISS via RRF)
        query_tokens = tokenize_lexical(query)
        sparse_indices = []
        if query_tokens:
            bm25_scores = bm25_index.get_scores(query_tokens)
            top_bm25 = np.argsort(bm25_scores)[::-1][:search_k]
            sparse_indices = [int(i) for i in top_bm25 if bm25_scores[i] > 0]

        fused_indices = reciprocal_rank_fusion(dense_indices, sparse_indices)[:fetch_k]
        hybrid_candidates = [chunk_records[i] for i in fused_indices]

        hybrid_rel = [1 if kw in c["text"].lower() else 0 for c in hybrid_candidates]
        hybrid_recalls.append(compute_recall_at_k(hybrid_rel, k))
        hybrid_ndcgs.append(compute_ndcg_at_k(hybrid_rel, total_relevant, k))

        # 3. Hybrid + Cross-Encoder Re-Ranking
        scores = reranker.predict([(query, c["text"]) for c in hybrid_candidates])
        reranked = [
            c for c, _ in sorted(zip(hybrid_candidates, scores), key=lambda x: x[1], reverse=True)
        ]
        rerank_rel = [1 if kw in c["text"].lower() else 0 for c in reranked]
        rerank_recalls.append(compute_recall_at_k(rerank_rel, k))
        rerank_ndcgs.append(compute_ndcg_at_k(rerank_rel, total_relevant, k))

    if evaluated_queries == 0:
        print("None of the expected keywords in EVAL_DATASET were found in your indexed documents.")
        print("Update EVAL_DATASET with queries and keywords matching your uploaded PDFs/TXTs.")
        return

    print(f"\n=== Retrieval Benchmark ({evaluated_queries} matching queries | K={k}, Fetch_K={fetch_k}) ===")
    print(f"1. FAISS-Only          -> Recall@{k}: {np.mean(faiss_recalls):.4f} | NDCG@{k}: {np.mean(faiss_ndcgs):.4f}")
    print(f"2. Hybrid (BM25+FAISS) -> Recall@{k}: {np.mean(hybrid_recalls):.4f} | NDCG@{k}: {np.mean(hybrid_ndcgs):.4f}")
    print(f"3. Hybrid+CrossEncoder -> Recall@{k}: {np.mean(rerank_recalls):.4f} | NDCG@{k}: {np.mean(rerank_ndcgs):.4f}\n")


if __name__ == "__main__":
    run_benchmark(k=3, fetch_k=15)
