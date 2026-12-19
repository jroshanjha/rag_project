import requests
import streamlit as st
import os


DEFAULT_API_URL = "http://" + "127.0.0.1:8000/ask"
API_URL = os.getenv("API_URL", DEFAULT_API_URL)

# BASE_URL = "http://127.0.0.1:8000"
# API_URL = f"{BASE_URL}/ask"
# API_URL = "http://127.0.0.1:8000"
# API_URL= "http://127.0.0"
#or http://localhost
# http://127.0.0.1:8000, http://127.0.0.1:5000, or http://127.0.0.1:11434)


# st.set_page_config(page_title="Free Local RAG Assistant", layout="centered")
# st.title("Free Local RAG Assistant")

# question = st.text_input("Ask a question about your documents:")
# top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=1, max_value=10, value=3)

# if st.button("Search & Answer") and question:
#     with st.spinner("Retrieving context and generating answer locally..."):
#         try:
#             res = requests.post(API_URL, json={"question": question, "top_k": top_k}, timeout=120)
#             res.raise_for_status()
#             data = res.json()

#             st.subheader("Answer")
#             st.write(data["answer"])

#             st.subheader("Retrieved Sources")
#             for i, src in enumerate(data["sources"], 1):
#                 with st.expander(f"{i}. {src['source']} (Similarity: {src['score']})"):
#                     st.write(src["text"])
#         except Exception as e:
#             st.error(f"Request failed: {e}")



# st.set_page_config(page_title="Free Local RAG Assistant", layout="centered")
# st.title("Free Local RAG Assistant")

# question = st.text_input("Ask a question about your documents:")
# top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=1, max_value=10, value=3)

# if st.button("Search & Answer") and question:
#     with st.spinner("Retrieving context and generating answer locally..."):
#         try:
#             res = requests.post(API_URL, json={"question": question, "top_k": top_k}, timeout=120)
#             res.raise_for_status()
#             data = res.json()

#             st.subheader("Answer")
#             st.write(data["answer"])

#             st.subheader("Retrieved Sources")
#             for i, src in enumerate(data["sources"], 1):
#                 with st.expander(f"{i}. {src['source']} (Similarity: {src['score']})"):
#                     st.write(src["text"])
#         except Exception as e:
#             st.error(f"Request failed: {e}")

st.set_page_config(page_title="Re-Ranked Local RAG", layout="centered")
st.title("Local RAG with Cross-Encoder Re-Ranking")

question = st.text_input("Ask a question about your documents:")
col1, col2 = st.columns(2)
with col1:
    fetch_k = st.slider("FAISS candidates (fetch_k)", min_value=5, max_value=30, value=15)
with col2:
    top_k = st.slider("Re-ranked chunks (top_k)", min_value=1, max_value=10, value=3)

if st.button("Search & Answer") and question:
    with st.spinner("Retrieving, re-ranking, and generating answer locally..."):
        try:
            res = requests.post(
                API_URL,
                json={
                    "question": question,
                    "fetch_k": max(fetch_k, top_k),
                    "top_k": top_k,
                },
                timeout=180,
            )
            res.raise_for_status()
            data = res.json()

            st.subheader("Answer")
            st.write(data["answer"])

            st.subheader("Re-Ranked Sources")
            for i, src in enumerate(data["sources"], 1):
                header = (
                    f"{i}. {src['source']} | "
                    f"Re-rank: {src['rerank_score']} | FAISS: {src['faiss_score']}"
                )
                with st.expander(header):
                    st.write(src["text"])
        except Exception as e:
            st.error(f"Request failed: {e}")