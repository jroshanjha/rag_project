# import os
# import pickle
# import faiss
# import numpy as np
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer

# DATA_DIR = "data"
# INDEX_DIR = "vectorstore"
# EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
#     os.makedirs(data_dir, exist_ok=True)
#     docs = []
#     for filename in os.listdir(data_dir):
#         filepath = os.path.join(data_dir, filename)
#         text = ""
#         if filename.endswith(".pdf"):
#             reader = PdfReader(filepath)
#             for page in reader.pages:
#                 text += (page.extract_text() or "") + "\n"
#         elif filename.endswith(".txt"):
#             with open(filepath, "r", encoding="utf-8") as f:
#                 text = f.read()
#         if text.strip():
#             docs.append({"source": filename, "text": text})
#     return docs


# def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
#     words = text.split()
#     chunks = []
#     step = chunk_size - overlap
#     for i in range(0, len(words), step):
#         chunk = " ".join(words[i : i + chunk_size])
#         if chunk:
#             chunks.append(chunk)
#     return chunks


# def build_index(embed_model: SentenceTransformer | None = None) -> tuple[faiss.Index | None, list[dict]]:
#     os.makedirs(INDEX_DIR, exist_ok=True)
#     raw_docs = load_documents(DATA_DIR)
#     if not raw_docs:
#         return None, []

#     chunk_records = []
#     for doc in raw_docs:
#         for chunk in chunk_text(doc["text"]):
#             chunk_records.append({"source": doc["source"], "text": chunk})

#     model = embed_model or SentenceTransformer(EMBED_MODEL_NAME)
#     texts = [c["text"] for c in chunk_records]
#     embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
#     embeddings = np.array(embeddings, dtype="float32")

#     index = faiss.IndexFlatIP(embeddings.shape[1])
#     index.add(embeddings)

#     faiss.write_index(index, os.path.join(INDEX_DIR, "index.faiss"))
#     with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
#         pickle.dump(chunk_records, f)

#     return index, chunk_records


# if __name__ == "__main__":
#     idx, records = build_index()
#     if idx is not None:
#         print(f"Indexed {len(records)} chunks into '{INDEX_DIR}/'.")
#     else:
#         print(f"No .pdf or .txt files found in '{DATA_DIR}/'.")


import os
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Create Folder 
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

INDEX_DIR = "vectorstore"
os.makedirs(INDEX_DIR, exist_ok=True)

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    os.makedirs(data_dir, exist_ok=True)
    docs = []
    for filename in os.listdir(data_dir):
        filepath = os.path.join(data_dir, filename)
        if not os.path.isfile(filepath):
            continue

        text = ""
        lower_name = filename.lower()
        try:
            if lower_name.endswith(".pdf"):
                reader = PdfReader(filepath)
                for page in reader.pages:
                    text += (page.extract_text() or "") + "\n"
            elif lower_name.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
        except Exception as e:
            print(f"Skipping '{filename}' due to read error: {e}")
            continue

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


def build_index(embed_model: SentenceTransformer | None = None) -> tuple[faiss.Index | None, list[dict]]:
    os.makedirs(INDEX_DIR, exist_ok=True)
    raw_docs = load_documents(DATA_DIR)
    if not raw_docs:
        return None, []

    chunk_records = []
    for doc in raw_docs:
        for chunk in chunk_text(doc["text"]):
            chunk_records.append({"source": doc["source"], "text": chunk})

    model = embed_model or SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c["text"] for c in chunk_records]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(INDEX_DIR, "index.faiss"))
    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(chunk_records, f)

    return index, chunk_records


if __name__ == "__main__":
    idx, records = build_index()
    if idx is not None:
        print(f"Indexed {len(records)} chunks into '{INDEX_DIR}/'.")
    else:
        print(f"No .pdf or .txt files found in '{DATA_DIR}/'.")
