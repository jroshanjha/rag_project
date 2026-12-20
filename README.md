# Local Conversational RAG with Re-Ranking, Redis & Observability

A 100% local, open-source Retrieval-Augmented Generation (RAG) stack requiring zero paid APIs.

A fully local, zero-API-cost Retrieval-Augmented Generation (RAG) stack featuring multi-turn query rewriting, two-stage dense retrieval + Cross-Encoder re-ranking, OCR-enabled document ingestion, Redis query caching, and Prometheus/Grafana observability.

```
rag_project/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI pipeline
├── grafana/
│   └── provisioning/
│       ├── datasources/
│       │   └── datasource.yml           # Auto-wires Prometheus
│       └── dashboards/
│           ├── dashboard.yml            # Dashboard provider config
│           └── rag_dashboard.json       # Pre-built RAG metrics dashboard
├── prometheus/
│   └── prometheus.yml
├── tests/
│   └── test_retrieval.py                # Unit tests for chunking & RRF fusion
├── data/
├── vectorstore/
├── ingest.py
├── app.py                               # Updated with Hybrid BM25 + FAISS + RRF
├── ui.py
├── evaluate.py
├── requirements.txt
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml                   # Mounts Grafana provisioning
└── README.md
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


## Architecture :- 
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` + **FAISS** (`IndexFlatIP`)
- **Re-Ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Generator:** `Qwen/Qwen2.5-1.5B-Instruct` via Hugging Face `transformers` with SSE token streaming
- **Backend:** FastAPI with multi-turn query rewriting and live document CRUD (`/upload`, `/documents`)
- **Frontend:** Streamlit conversational UI (`st.chat_message` + `st.write_stream`)
- **Cache & Monitoring:** Redis query cache + Prometheus metrics + Grafana dashboards

## Quickstart :- 
1. **Launch all services:**
   ```bash
   docker compose up --build -d
   ```
   *(Remove the `deploy.resources` GPU block in `docker-compose.yml` if running on a CPU-only host.)*

2. **Access the interfaces:**
   - **Streamlit Chat UI:** http://localhost:8501
   - **FastAPI Docs:** http://localhost:8000/docs
   - **Prometheus:** http://localhost:9090
   - **Grafana:** http://localhost:3000 (default login: `admin` / `admin` — add `http://prometheus:9090` as a Prometheus data source)

3. **Run Retrieval Benchmark (Recall@K & NDCG@K):**
   ```bash
   docker compose exec backend python evaluate.py
   ```

1. **Ingestion (`ingest.py`)**: Extracts text from `.pdf` (using `PyMuPDF` with automatic `RapidOCR` fallback for scanned pages) and `.txt` files, chunks text with overlap, embeds using `all-MiniLM-L6-v2`, and stores vectors in FAISS.

2. **Backend API (`app.py`)**:
   - **Multi-Turn Query Rewriting**: Uses `Qwen/Qwen2.5-1.5B-Instruct` to rewrite follow-up questions into standalone queries using recent chat turns.

   - **Two-Stage Retrieval**: Fetches `fetch_k` candidates from FAISS and re-ranks down to `top_k` using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

   - **Redis Caching**: Hashes normalized standalone queries + retrieval parameters (`SHA-256`) for instant repeated responses, with automatic cache invalidation on file upload or deletion.

   - **Observability**: Exposes request cache hits/misses, retrieval latency histograms, and token throughput at `/metrics`.

3. **Frontend (`ui.py`)**: Streamlit conversational interface (`st.chat_message` / `st.chat_input`) with live SSE token streaming and sidebar document management.

4. **Evaluation (`evaluate.py`)**: Standalone benchmark calculating `Recall@K` and `NDCG@K` to compare FAISS-only retrieval against Cross-Encoder re-ranking.

## Quickstart:- 

### Option A: Run Locally (Without Docker)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

2. Start the FastAPI backend:bash
- uvicorn app:app --reload

3. Start the Streamlit frontend in a second terminal:bash
-  streamlit run ui.py

Option B: Run Full Stack with Docker Compose

(Note: If you do not have an NVIDIA GPU, remove the deploy.resources block from docker-compose.yml before starting.)
- docker compose up --build -d

# Service Ports & Endpoints

- Service / Endpoint	URL / Port	Description

1. Streamlit Chat UI
	http://localhost:8501	Conversational UI & sidebar document manager

2. FastAPI Docs (Swagger)
	http://localhost:8000/docs	Interactive API documentation

- POST /ask/stream
- http://localhost:8000/ask/stream	Multi-turn SSE streaming RAG endpoint

- GET /documents
- http://localhost:8000/documents   Lists indexed documents and total chunk count

- POST /upload
- http://localhost:8000/upload	Uploads .pdf/.txt, rebuilds FAISS, clears cache

- DELETE /documents/{filename}
- http://localhost:8000/documents/{filename}  Deletes document, rebuilds FAISS, clears cache

- GET /metrics
- http://localhost:8000/metrics	Prometheus scrape metrics endpoint

- Prometheus UI
- http://localhost:9090	Metrics explorer & target health

- Grafana Dashboard
- http://localhost:3000	Visualization UI (default login: admin / admin)

- Redis
- Localhost:6379	Query response cache (TTL = 3600s)






Local Hybrid Retrieval-Augmented Generation (RAG) Platform | Python, FastAPI, PyTorch, Hugging Face, FAISS, Redis, Docker
• Engineered an end-to-end, zero-API-cost conversational RAG system combining FAISS dense vector search and BM25 lexical retrieval via Reciprocal Rank Fusion (RRF), followed by Cross-Encoder (ms-marco-MiniLM) re-ranking to improve retrieval precision (Recall@K / NDCG@K).
• Built a FastAPI streaming backend powered by Qwen2.5-1.5B-Instruct (TextIteratorStreamer + SSE) with multi-turn query contextualization, thread-safe live document ingestion/deletion, and Redis query caching with automatic invalidation.
• Containerized the full multi-service architecture (FastAPI, Streamlit, Redis, Prometheus, Grafana) using Docker Compose with GPU passthrough, automated observability dashboards, and a GitHub Actions CI/CD pipeline (ruff, pytest).

.............................................................................
.............................................................................


Production Local RAG System | FastAPI, Hugging Face Transformers, FAISS, BM25, Redis, Docker, Grafana
• Architected a 100% local conversational RAG pipeline featuring hybrid FAISS + BM25 retrieval (RRF), Cross-Encoder re-ranking, multi-turn query rewriting, and real-time token streaming via Qwen2.5-1.5B-Instruct.
• Deployed a containerized microservice stack with Redis caching, hot-reload document CRUD APIs, Prometheus/Grafana latency and throughput dashboards, and GitHub Actions CI testing.


1. Hybrid Search (BM25 + FAISS via Reciprocal Rank Fusion): Combines lexical keyword search (rank-bm25) with dense FAISS semantic search before Cross-Encoder re-ranking, dramatically improving accuracy on exact terms, acronyms, and product codes.

2. Pre-Built Grafana Dashboard & Auto-Provisioning: Automatically configures Prometheus as a data source and loads a ready-to-use RAG Observability Dashboard on startup (http://localhost:3000)—no manual UI setup needed.

3. GitHub Actions CI/CD Workflow (.github/workflows/ci.yml): Automatically runs ruff linting, pytest unit tests, and Docker build validation on every push or pull request.

- Hybrid Search (BM25 + FAISS via RRF), Auto-Provisioned Grafana Dashboard, and GitHub Actions CI/CD pipeline.