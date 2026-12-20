# Unit Tests & GitHub Actions CI/CD
# tests/test_retrieval.py

from ingest import chunk_text


def reciprocal_rank_fusion(
    dense_indices: list[int],
    sparse_indices: list[int],
    k: int = 60,
) -> list[tuple[int, float]]:
    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sparse_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def test_chunk_text_overlap():
    words = [f"word{i}" for i in range(120)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=50, overlap=10)

    assert len(chunks) == 3
    assert chunks[0].split()[0] == "word0"
    assert chunks[1].split()[0] == "word40"
    assert chunks[2].split()[0] == "word80"


def test_rrf_prioritizes_shared_top_candidates():
    dense = [2, 0, 1]
    sparse = [1, 2, 3]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)

    # Doc 2 is rank 0 in dense and rank 1 in sparse -> highest combined RRF score
    assert fused[0][0] == 2
    assert fused[1][0] == 1

