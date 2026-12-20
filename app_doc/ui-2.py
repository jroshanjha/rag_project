# import json
# import os
# import requests
# import streamlit as st

# BACKEND_BASE_URL = os.getenv("BACKEND_URL", "http://" + "127.0.0.1:8000")
# STREAM_URL = f"{BACKEND_BASE_URL}/ask/stream"
# UPLOAD_URL = f"{BACKEND_BASE_URL}/upload"

# st.set_page_config(page_title="Streaming Local RAG", layout="centered")
# st.title("Local RAG with Live Upload & Streaming")

# # --- Sidebar: Live Document Upload & Indexing ---
# with st.sidebar:
#     st.header("Knowledge Base")
#     uploaded_files = st.file_uploader(
#         "Upload PDF or TXT documents",
#         type=["pdf", "txt"],
#         accept_multiple_files=True,
#     )
#     if st.button("Upload & Re-Index") and uploaded_files:
#         with st.spinner("Uploading and updating FAISS index..."):
#             try:
#                 files_payload = [
#                     ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
#                     for f in uploaded_files
#                 ]
#                 res = requests.post(UPLOAD_URL, files=files_payload, timeout=120)
#                 res.raise_for_status()
#                 info = res.json()
#                 st.success(
#                     f"Indexed {len(info['uploaded'])} file(s). "
#                     f"Total chunks in store: {info['total_chunks']}"
#                 )
#             except Exception as e:
#                 st.error(f"Upload failed: {e}")

#     st.divider()
#     fetch_k = st.slider("FAISS candidates (fetch_k)", min_value=5, max_value=30, value=15)
#     top_k = st.slider("Re-ranked chunks (top_k)", min_value=1, max_value=10, value=3)

# # --- Main Area: Question & Streaming Response ---
# question = st.text_input("Ask a question about your documents:")

# if st.button("Search & Answer") and question:
#     sources_holder = []

#     def token_stream():
#         with requests.post(
#             STREAM_URL,
#             json={
#                 "question": question,
#                 "fetch_k": max(fetch_k, top_k),
#                 "top_k": top_k,
#             },
#             stream=True,
#             timeout=180,
#         ) as resp:
#             resp.raise_for_status()
#             for raw_line in resp.iter_lines(decode_unicode=True):
#                 if raw_line and raw_line.startswith("data: "):
#                     event = json.loads(raw_line[6:])
#                     if event["type"] == "token":
#                         yield event["content"]
#                     elif event["type"] == "sources":
#                         sources_holder.extend(event["content"])

#     try:
#         st.subheader("Answer")
#         st.write_stream(token_stream)

#         if sources_holder:
#             st.subheader("Re-Ranked Sources")
#             for i, src in enumerate(sources_holder, 1):
#                 header = (
#                     f"{i}. {src['source']} | "
#                     f"Re-rank: {src['rerank_score']} | FAISS: {src['faiss_score']}"
#                 )
#                 with st.expander(header):
#                     st.write(src["text"])
#     except Exception as e:
#         st.error(f"Streaming request failed: {e}")


# Version :- 2
# (Conversational UI + Safe File Deletion)

import json
import os
from urllib.parse import quote
import requests
import streamlit as st

BACKEND_BASE_URL = os.getenv("BACKEND_URL", "http://" + "127.0.0.1:8000")
STREAM_URL = f"{BACKEND_BASE_URL}/ask/stream"
UPLOAD_URL = f"{BACKEND_BASE_URL}/upload"
DOCS_URL = f"{BACKEND_BASE_URL}/documents"

st.set_page_config(page_title="Conversational Local RAG", layout="centered")
st.title("Conversational Local RAG")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Knowledge Base Management & Parameters ---
with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Add PDF or TXT files",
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
                st.rerun()
            except Exception as e:
                st.error(f"Upload failed: {e}")

    # List and delete indexed files
    try:
        doc_res = requests.get(DOCS_URL, timeout=10)
        if doc_res.ok:
            doc_data = doc_res.json()
            st.caption(f"Total indexed chunks: **{doc_data['total_chunks']}**")
            for fname in doc_data["documents"]:
                col_name, col_del = st.columns([4, 1])
                col_name.write(f"📄 `{fname}`")
                if col_del.button("🗑️", key=f"del_{fname}", help=f"Delete {fname}"):
                    del_res = requests.delete(
                        f"{DOCS_URL}/{quote(fname, safe='')}", timeout=60
                    )
                    if del_res.ok:
                        st.rerun()
    except Exception:
        st.warning("Backend unreachable.")

    st.divider()
    fetch_k = st.slider("FAISS candidates (fetch_k)", 5, 30, 15)
    top_k = st.slider("Re-ranked chunks (top_k)", 1, 10, 3)

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- Render Existing Conversation ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("standalone_query") and msg["standalone_query"] != msg.get("raw_question"):
            st.caption(f"🔍 *Searched as:* `{msg['standalone_query']}`")
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Re-Ranked Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{i}. {src['source']}** "
                        f"(Re-rank: `{src['rerank_score']}` | FAISS: `{src['faiss_score']}`)"
                    )
                    st.write(src["text"])

# --- Chat Input & Live Streaming ---
if prompt := st.chat_input("Ask a question or follow-up about your documents..."):
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        meta_holder = {"standalone_query": prompt, "sources": []}
        query_caption = st.empty()

        def token_stream():
            with requests.post(
                STREAM_URL,
                json={
                    "question": prompt,
                    "history": history_payload,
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
                        if event["type"] == "meta":
                            meta_holder["standalone_query"] = event["standalone_query"]
                            meta_holder["sources"] = event["sources"]
                            if event["standalone_query"] != prompt:
                                query_caption.caption(
                                    f"🔍 *Searched as:* `{event['standalone_query']}`"
                                )
                        elif event["type"] == "token":
                            yield event["content"]

        try:
            full_answer = st.write_stream(token_stream)
            sources = meta_holder["sources"]

            if sources:
                with st.expander("View Re-Ranked Sources"):
                    for i, src in enumerate(sources, 1):
                        st.markdown(
                            f"**{i}. {src['source']}** "
                            f"(Re-rank: `{src['rerank_score']}` | FAISS: `{src['faiss_score']}`)"
                        )
                        st.write(src["text"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                    "raw_question": prompt,
                    "standalone_query": meta_holder["standalone_query"],
                    "sources": sources,
                }
            )
        except Exception as e:
            st.error(f"Request failed: {e}")
