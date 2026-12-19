# rag_project
## Complete, production-structured Retrieval-Augmented Generation (RAG) project built with Python, FastAPI, FAISS, Sentence-Transformers, and Streamlit.

I have uses local open-source embeddings (all-MiniLM-L6-v2) so vector search runs locally with zero embedding API costs, paired with an OpenAI-compatible LLM client for generation.

#  Project Structure :- 
```
rag_project/
├── data/
│   └── sample.pdf          # Place any PDF or .txt file here
├── vectorstore/            # Auto-generated FAISS index & chunks
├── ingest.py               # Document chunking & embedding script
├── app.py                  # FastAPI backend API
├── ui.py                   # Streamlit frontend interface
├── requirements.txt
└── .env                    # Store your API key here
```

# Create System Environment 
- python -m venv venv
- source venv/bin/activate

# Dependencies & Environment
- requirements.txt:

# Install everything:
- pip install -r requirements.txt
- python -m venv R:\rag_project\venv

# Step 1: Ingestion Pipeline (ingest.py)
- This script loads .pdf and .txt files from data/, splits them into overlapping chunks, generates dense embeddings, and saves a local FAISS index.

# Step 2: FastAPI Backend (app.py)
- This service loads the FAISS index into memory on startup, retrieves the top-k relevant chunks for a user question, and generates a grounded answer

# Step 3: Streamlit Frontend (ui.py)
- A clean web interface to query the FastAPI backend and inspect the retrieved source chunks.

# Run the ingestor
python ingest.py

# How to Run the Project

1. Add documents: Drop one or more .pdf or .txt files into the data/ directory.
2. Build the vector index:bash
- python ingest.py

# Run the FastAPI backend
- Start the FastAPI backend (Terminal 1):bash
- uvicorn app:app --reload
- uvicorn app:app --reload --port 8000

# Run the Streamlit frontend
- Launch the Streamlit UI (Terminal 2):bash
- streamlit run ui.py
- streamlit run ui.py

- Local URL: http://localhost:8501
- Network URL: http://192.168.1.3:8501

1. Ingest documents: python ingest.py
2. Start FastAPI backend: uvicorn app:app --reload --port 8000 (first run will automatically download flan-t5-base, ~990 MB)
3. Start Streamlit UI: streamlit run ui.py

- all-MiniLM-L6-v2 truncates inputs longer than 256 word pieces (tokens) by default—roughly 900 characters—and outputs a fixed 384-dimensional embedding vector.

# Other default size specs

- • Model / weight size: ~80 MB on disk (22.7M parameters).
- • VRAM footprint: ~0.15 GB at FP16