"""
streamlit_app.py
Minimal chat-style UI for the RAG pipeline — no FastAPI needed,
runs the pipeline directly in-process. Great for demos/screenshots.

Run with:
    streamlit run streamlit_app.py
"""

import streamlit as st
from pathlib import Path

from app.extract import extract_text_from_pdf
from app.chunker import chunk_pages
from app.embeddings import get_embedder
from app.vectorstore import VectorStore
from app.rag_chain import answer_question

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄")
st.title("📄 Ask your documents")

if "store" not in st.session_state:
    st.session_state.store = None
if "history" not in st.session_state:
    st.session_state.history = []

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and st.button("Process document"):
    with st.spinner("Extracting, chunking, embedding..."):
        temp_path = Path("data/uploads") / uploaded_file.name
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(uploaded_file.read())

        pages = extract_text_from_pdf(str(temp_path))
        chunks = chunk_pages(pages, source_name=uploaded_file.name)

        embedder = get_embedder()
        vectors = embedder.embed([c.text for c in chunks])

        store = VectorStore(dim=vectors.shape[1])
        store.add(vectors, chunks)
        st.session_state.store = store

    st.success(f"Indexed {len(chunks)} chunks from {len(pages)} pages.")

st.divider()

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.write(text)

question = st.chat_input("Ask a question about your document...")

if question:
    if st.session_state.store is None:
        st.error("Upload and process a document first.")
    else:
        st.session_state.history.append(("user", question))
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Thinking..."):
            result = answer_question(question, st.session_state.store)

        answer = result["answer"]
        if result["sources"]:
            answer += "\n\n**Sources:** " + ", ".join(result["sources"])

        st.session_state.history.append(("assistant", answer))
        with st.chat_message("assistant"):
            st.write(answer)
