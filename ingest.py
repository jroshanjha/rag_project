import os
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
INDEX_DIR = "vectorstore"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
def load_documents(data_dir: str) -> list[dict]:
    docs = []
    for filename in os.listdir(data_dir):
        filepath = os.path.join(data_dir, filename)
        text = ""
        if filename.endswith(".pdf"):
            reader = PdfReader(filepath)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        elif filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
        if text.strip():
            docs.append({"source": filename, "text": text})
    return docs

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def build_index():
    os.makedirs(INDEX_DIR, exist_ok=True)
    raw_docs = load_documents(DATA_DIR)
    if not raw_docs:
        print(f"No .pdf or .txt files found in '{DATA_DIR}/'.")
        return

    chunk_records = []
    for doc in raw_docs:
        for chunk in chunk_text(doc["text"]):
            chunk_records.append({"source": doc["source"], "text": chunk})

    print(f"Embedding {len(chunk_records)} chunks...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c["text"] for c in chunk_records]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Inner product on normalized vectors equals cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(INDEX_DIR, "index.faiss"))
    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(chunk_records, f)

    print(f"Saved FAISS index with {index.ntotal} vectors to '{INDEX_DIR}/'.")

if __name__ == "__main__":
    build_index()
