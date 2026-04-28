import os
import tempfile
from dataclasses import dataclass

import streamlit as st
from langchain_anthropic import ChatAnthropic
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import AppConfig


@dataclass(frozen=True)
class ProcessedPdf:
    chain: ConversationalRetrievalChain
    chunk_count: int
    page_count: int
    file_name: str


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name):
    return HuggingFaceEmbeddings(model_name=model_name)


def save_uploaded_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        uploaded_file.seek(0)
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


def load_pdf_documents(uploaded_file):
    tmp_path = save_uploaded_pdf(uploaded_file)
    try:
        return PyPDFLoader(tmp_path).load()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def split_documents(documents, config):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_chain(chunks, config):
    embeddings = load_embeddings(config.embedding_model)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatAnthropic(
        model=config.anthropic_model,
        temperature=config.temperature,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": config.retriever_k}),
        memory=memory,
        return_source_documents=True,
    )


def process_pdf(uploaded_file, config=None):
    config = config or AppConfig()
    documents = load_pdf_documents(uploaded_file)
    chunks = split_documents(documents, config)

    if not chunks:
        raise ValueError("No readable text was found in this PDF.")

    return ProcessedPdf(
        chain=build_chain(chunks, config),
        chunk_count=len(chunks),
        page_count=len(documents),
        file_name=uploaded_file.name,
    )


def format_source_label(doc, index):
    page = doc.metadata.get("page")
    page_label = page + 1 if isinstance(page, int) else "N/A"
    source = doc.metadata.get("source")
    file_label = os.path.basename(source) if source else "uploaded PDF"
    return f"Source {index + 1} | Page {page_label} | {file_label}"


def source_preview(doc, max_chars=500):
    text = " ".join(doc.page_content.split())
    return text[:max_chars] + ("..." if len(text) > max_chars else "")
