import json
import os
import requests
import streamlit as st

BACKEND_BASE_URL = os.getenv("BACKEND_URL", "http://" + "127.0.0.1:8000")
STREAM_URL = f"{BACKEND_BASE_URL}/ask/stream"
UPLOAD_URL = f"{BACKEND_BASE_URL}/upload"

st.set_page_config(page_title="Streaming Local RAG", layout="centered")
st.title("Local RAG with Live Upload & Streaming")

# --- Sidebar: Live Document Upload & Indexing ---
with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Upload & Re-Index") and uploaded_files:
        with st.spinner("Uploading and updating FAISS index..."):
            try:
                files_payload = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in uploaded_files
                ]
                res = requests.post(UPLOAD_URL, files=files_payload, timeout=120)
                res.raise_for_status()
                info = res.json()
                st.success(
                    f"Indexed {len(info['uploaded'])} file(s). "
                    f"Total chunks in store: {info['total_chunks']}"
                )
            except Exception as e:
                st.error(f"Upload failed: {e}")

    st.divider()
    fetch_k = st.slider("FAISS candidates (fetch_k)", min_value=5, max_value=30, value=15)
    top_k = st.slider("Re-ranked chunks (top_k)", min_value=1, max_value=10, value=3)

# --- Main Area: Question & Streaming Response ---
question = st.text_input("Ask a question about your documents:")

if st.button("Search & Answer") and question:
    sources_holder = []

    def token_stream():
        with requests.post(
            STREAM_URL,
            json={
                "question": question,
                "fetch_k": max(fetch_k, top_k),
                "top_k": top_k,
            },
            stream=True,
            timeout=180,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if raw_line and raw_line.startswith("data: "):
                    event = json.loads(raw_line[6:])
                    if event["type"] == "token":
                        yield event["content"]
                    elif event["type"] == "sources":
                        sources_holder.extend(event["content"])

    try:
        st.subheader("Answer")
        st.write_stream(token_stream)

        if sources_holder:
            st.subheader("Re-Ranked Sources")
            for i, src in enumerate(sources_holder, 1):
                header = (
                    f"{i}. {src['source']} | "
                    f"Re-rank: {src['rerank_score']} | FAISS: {src['faiss_score']}"
                )
                with st.expander(header):
                    st.write(src["text"])
    except Exception as e:
        st.error(f"Streaming request failed: {e}")
