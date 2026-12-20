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
- venv/Scripts/activate.bat

# Dependencies & Environment
- requirements.txt:-

# Install everything:-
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

1. Stronger LLM: Qwen/Qwen2.5-1.5B-Instruct via Hugging Face transformers for sharper reasoning and instruction-following.
2. Two-Stage Retrieval + Re-Ranking: Fast FAISS vector search (top 15 candidates) followed by a Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) to score and select the true top-k chunks.

3. Full Dockerization: Separate Dockerfile configs and a docker-compose.yml with shared persistent volumes so the FAISS index and downloaded Hugging Face models don't re-download on restart.


# uild & Launch with Docker

1. Place your .pdf or .txt files inside data/.
2. Build the vector index once (either locally or via Docker)
- docker compose run --rm backend python ingest.py
- docker compose up --build -d


1. Live Document Upload & Hot-Reload (/upload endpoint): Upload .pdf or .txt files directly from the Streamlit sidebar to re-index and hot-swap the live FAISS index in memory without restarting containers.

2. Real-Time Token Streaming (/ask/stream endpoint): Uses Hugging Face TextIteratorStreamer + FastAPI StreamingResponse so Qwen2.5-1.5B-Instruct types out answers word-by-word in Streamlit via st.write_stream, sending the re-ranked source metadata right after.

3. NVIDIA GPU Passthrough (docker-compose.yml): Configured with deploy.resources.reservations.devices to automatically leverage an NVIDIA GPU when available (and cleanly fall back to CPU if not).

- docker compose up --build -d

1. Terminal 1 (Backend): uvicorn app:app
2. Terminal 2 (Frontend): streamlit run ui.py
3. Upload a .pdf or .txt file in the Streamlit sidebar, click Upload & Re-Index, and ask your question.


If you want 10x faster CPU speeds (under 2–3 seconds per response), let me know if you'd like to switch the LLM backend to Ollama or llama.cpp (GGUF), or share whether you have an NVIDIA/AMD GPU installed.


- Multi-turn chat memory (st.chat_message + conversation history rewriting) so users can ask follow-up questions

- Document deletion & management in the sidebar to inspect or remove individual indexed files

- Automated RAG evaluation (Recall@K and NDCG@K) to benchmark your Cross-Encoder re-ranking gains


# 1. Start the full stack
docker compose up --build -d

# 2. (Optional) Run the retrieval benchmark inside the backend container
docker compose exec backend python evaluate.py


1. Terminal 1 (FastAPI Backend): uvicorn app:app
2. Terminal 2 (Streamlit UI): streamlit run ui.py
3. Benchmark Script (after uploading docs): python evaluate.py

- python -c "from ingest import load_documents; docs = load_documents(); print([(d['source'], len(d['text'])) for d in docs])"


- Add Prometheus & Grafana observability (tracking API latency, request count, and token speed) to docker-compose.yml

- Set up Redis caching for repeated queries

- Generate a README.md documenting the architecture and API endpoints for your repository


1. Redis Semantic/Exact Query Caching (redis): Caches standalone query + retrieval parameters (top_k, fetch_k) to serve repeated answers and sources instantaneously, with automatic cache invalidation whenever documents are uploaded or deleted.

2. Prometheus & Grafana Monitoring (prometheus-client): Tracks request volume, endpoint latency histograms, cache hits/misses, and generation throughput at /metrics, scraped by Prometheus and visualized in Grafana.

3. Repository README.md: Ready-to-commit documentation covering the architecture, quickstart, endpoints, and monitoring ports.

- uvicorn app:app --reload --reload-exclude "ui.py" --reload-exclude "data/*" --reload-exclude "vectorstore/*"

