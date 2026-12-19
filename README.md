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
