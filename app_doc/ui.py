import requests
import streamlit as st
from streamlit_chat import message
API_URL = "http://127.0.0"

st.set_page_config(page_title="Document RAG Assistant", layout="centered")
st.title("Document RAG Assistant")

question = st.text_input("Ask a question about your documents:")
top_k = st.slider("Number of chunks to retrieve (top_k)", min_value=1, max_value=10, value=3)

if st.button("Search & Answer") and question:
    with st.spinner("Retrieving context and generating answer..."):
        try:
            res = requests.post(API_URL, json={"question": question, "top_k": top_k}, timeout=60)
            res.raise_for_status()
            data = res.json()
            st.subheader("Answer")
            st.write(data["answer"])
            st.subheader("Retrieved Sources")
            for i, src in enumerate(data["sources"], 1):
                with st.expander(f"{i}. {src['source']} (Similarity: {src['score']})"):
                    st.write(src["text"])
        except Exception as e:
            st.error(f"Request failed: {e}")