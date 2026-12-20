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


# import os
# import pickle
# import faiss
# import numpy as np
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer

# # Create Folder 
# DATA_DIR = "data"
# os.makedirs(DATA_DIR, exist_ok=True)

# INDEX_DIR = "vectorstore"
# os.makedirs(INDEX_DIR, exist_ok=True)

# EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
# def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
#     os.makedirs(data_dir, exist_ok=True)
#     docs = []
#     for filename in os.listdir(data_dir):
#         filepath = os.path.join(data_dir, filename)
#         if not os.path.isfile(filepath):
#             continue

#         text = ""
#         lower_name = filename.lower()
#         try:
#             if lower_name.endswith(".pdf"):
#                 reader = PdfReader(filepath)
#                 for page in reader.pages:
#                     text += (page.extract_text() or "") + "\n"
#             elif lower_name.endswith(".txt"):
#                 with open(filepath, "r", encoding="utf-8", errors="replace") as f:
#                     text = f.read()
#         except Exception as e:
#             print(f"Skipping '{filename}' due to read error: {e}")
#             continue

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

# import os
# import pickle
# import faiss
# import numpy as np
# from pypdf import PdfReader
# from sentence_transformers import SentenceTransformer

# try:
#     import fitz  # PyMuPDF
# except ImportError:
#     fitz = None

# DATA_DIR = "data"
# os.makedirs(DATA_DIR, exist_ok=True)

# INDEX_DIR = "vectorstore"
# os.makedirs(INDEX_DIR, exist_ok=True)

# EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


# def extract_pdf_text(filepath: str) -> str:
#     text = ""
#     if fitz is not None:
#         with fitz.open(filepath) as doc:
#             for page in doc:
#                 text += (page.get_text("text") or "") + "\n"
#         if text.strip():
#             return text

#     # Fallback to pypdf
#     reader = PdfReader(filepath)
#     for page in reader.pages:
#         text += (page.extract_text() or "") + "\n"
#     return text


# def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
#     os.makedirs(data_dir, exist_ok=True)
#     docs = []
#     for filename in os.listdir(data_dir):
#         filepath = os.path.join(data_dir, filename)
#         if not os.path.isfile(filepath):
#             continue

#         text = ""
#         lower_name = filename.lower()
#         try:
#             if lower_name.endswith(".pdf"):
#                 text = extract_pdf_text(filepath)
#             elif lower_name.endswith(".txt"):
#                 with open(filepath, "r", encoding="utf-8", errors="replace") as f:
#                     text = f.read()
#         except Exception as e:
#             print(f"Skipping '{filename}' due to read error: {e}")
#             continue

#         if text.strip():
#             docs.append({"source": filename, "text": text})
#         else:
#             print(f"Warning: '{filename}' has no extractable text (possibly a scanned image PDF).")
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
#     index_path = os.path.join(INDEX_DIR, "index.faiss")
#     chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

#     raw_docs = load_documents(DATA_DIR)
#     if not raw_docs:
#         for p in (index_path, chunks_path):
#             if os.path.exists(p):
#                 os.remove(p)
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

#     faiss.write_index(index, index_path)
#     with open(chunks_path, "wb") as f:
#         pickle.dump(chunk_records, f)

#     return index, chunk_records


# if __name__ == "__main__":
#     idx, records = build_index()
#     if idx is not None:
#         print(f"Indexed {len(records)} chunks into '{INDEX_DIR}/'.")
#     else:
#         print(f"No extractable text found in '{DATA_DIR}/'.")

import os
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf  # Fallback for older PyMuPDF versions
    except ImportError:
        pymupdf = None

try:
    from rapidocr_onnxruntime import RapidOCR
    ocr_engine = RapidOCR()
except ImportError:
    ocr_engine = None

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

INDEX_DIR = "vectorstore"
os.makedirs(INDEX_DIR, exist_ok=True)

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def extract_pdf_text(filepath: str) -> str:
    text_parts = []

    if pymupdf is not None:
        with pymupdf.open(filepath) as doc:
            for page_num, page in enumerate(doc, 1):
                page_text = (page.get_text("text") or "").strip()

                # Fallback to OCR if page has no selectable digital text
                if not page_text and ocr_engine is not None:
                    print(f"Running OCR on '{os.path.basename(filepath)}' page {page_num}...")
                    pix = page.get_pixmap(dpi=200)
                    img_bytes = pix.tobytes("png")
                    ocr_result, _ = ocr_engine(img_bytes)
                    if ocr_result:
                        page_text = " ".join([line[1] for line in ocr_result])

                if page_text:
                    text_parts.append(page_text)

        return "\n".join(text_parts)

    # Fallback to pypdf if PyMuPDF is not installed
    reader = PdfReader(filepath)
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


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
                text = extract_pdf_text(filepath)
            elif lower_name.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
        except Exception as e:
            print(f"Skipping '{filename}' due to read error: {e}")
            continue

        if text.strip():
            docs.append({"source": filename, "text": text})
        else:
            print(f"Warning: '{filename}' produced no extractable text.")
    return docs


# def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list[str]:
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
    index_path = os.path.join(INDEX_DIR, "index.faiss")
    chunks_path = os.path.join(INDEX_DIR, "chunks.pkl")

    raw_docs = load_documents(DATA_DIR)
    if not raw_docs:
        for p in (index_path, chunks_path):
            if os.path.exists(p):
                os.remove(p)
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

    faiss.write_index(index, index_path)
    with open(chunks_path, "wb") as f:
        pickle.dump(chunk_records, f)

    return index, chunk_records


if __name__ == "__main__":
    idx, records = build_index()
    if idx is not None:
        print(f"Indexed {len(records)} chunks into '{INDEX_DIR}/'.")
    else:
        print(f"No extractable text found in '{DATA_DIR}/'.")
