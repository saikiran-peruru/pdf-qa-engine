import json

import streamlit as st
from dotenv import load_dotenv

from config import AppConfig, has_anthropic_key
from rag_engine import format_source_label, process_pdf, source_preview


def initialize_state():
    defaults = {
        "chain": None,
        "chat_history": [],
        "document_meta": None,
        "last_sources": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar(config):
    st.header("Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    st.divider()
    st.header("Retrieval")
    st.caption(f"Embedding model: `{config.embedding_model}`")
    st.caption(f"Chunking: `{config.chunk_size}` chars / `{config.chunk_overlap}` overlap")
    st.caption(f"Top-k sources: `{config.retriever_k}`")

    return uploaded_file


def render_status():
    meta = st.session_state.document_meta
    if not meta:
        st.info("Upload and process a PDF to start asking grounded questions.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Pages", meta["page_count"])
    c2.metric("Chunks", meta["chunk_count"])
    c3.metric("Sources", "Top 4")
    st.caption(f"Active document: `{meta['file_name']}`")


def render_chat_history():
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])


def render_sources(source_docs):
    if not source_docs:
        return

    with st.expander("Sources used"):
        for index, doc in enumerate(source_docs):
            st.markdown(f"**{format_source_label(doc, index)}**")
            st.write(source_preview(doc))
            st.divider()


def render_exports():
    if not st.session_state.chat_history:
        return

    transcript = "\n\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in st.session_state.chat_history
    )
    payload = {
        "document": st.session_state.document_meta,
        "messages": st.session_state.chat_history,
    }

    c1, c2 = st.columns(2)
    c1.download_button("Download Chat", transcript, "pdf_qa_chat.md", use_container_width=True)
    c2.download_button(
        "Download JSON",
        json.dumps(payload, indent=2),
        "pdf_qa_session.json",
        use_container_width=True,
    )


def main():
    load_dotenv()
    config = AppConfig()

    st.set_page_config(page_title="PDF Q&A Engine", page_icon="📄", layout="wide")
    initialize_state()

    st.title("📄 PDF Q&A Engine")
    st.caption("Ask grounded questions over uploaded PDFs with FAISS retrieval and Claude.")

    with st.sidebar:
        uploaded_file = render_sidebar(config)

        process_disabled = uploaded_file is None or not has_anthropic_key()
        if not has_anthropic_key():
            st.warning("Add `ANTHROPIC_API_KEY` to `.env` before processing a PDF.")

        if st.button("Process PDF", type="primary", use_container_width=True, disabled=process_disabled):
            with st.spinner("Indexing PDF..."):
                processed = process_pdf(uploaded_file, config)
                st.session_state.chain = processed.chain
                st.session_state.chat_history = []
                st.session_state.last_sources = []
                st.session_state.document_meta = {
                    "file_name": processed.file_name,
                    "page_count": processed.page_count,
                    "chunk_count": processed.chunk_count,
                    "model": config.anthropic_model,
                    "embedding_model": config.embedding_model,
                }
            st.success("PDF indexed and ready.")

        if st.button("Clear Session", use_container_width=True):
            st.session_state.chain = None
            st.session_state.chat_history = []
            st.session_state.last_sources = []
            st.session_state.document_meta = None
            st.rerun()

    render_status()
    render_chat_history()

    if prompt := st.chat_input("Ask a question about your PDF"):
        if st.session_state.chain is None:
            st.warning("Please upload and process a PDF first.")
            return

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.spinner("Searching sources and drafting an answer..."):
            response = st.session_state.chain.invoke({"question": prompt})

        answer = response["answer"]
        source_docs = response.get("source_documents", [])
        st.session_state.last_sources = source_docs

        with st.chat_message("assistant"):
            st.write(answer)
            render_sources(source_docs)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    render_exports()


if __name__ == "__main__":
    main()
