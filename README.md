# PDF Q&A Engine

A document question-answering app that lets users upload a PDF, index its contents locally with embeddings, and ask grounded questions through a conversational RAG pipeline.

## What It Does

The app turns a PDF into searchable chunks, stores them in a FAISS vector index, retrieves the most relevant passages for each question, and sends those passages to Claude through LangChain. Answers include source snippets so users can verify where the response came from.

## Features

- PDF upload and parsing
- Recursive text chunking with overlap
- Local Hugging Face sentence embeddings
- FAISS vector search
- Conversational Q&A with Claude
- Source citations with page numbers and snippets
- Chat export as Markdown or JSON
- Dockerfile and Kubernetes manifests
- GitHub-safe environment and secret examples
- Unit tests for helper logic

## Architecture

```text
PDF upload
  -> PyPDFLoader
  -> RecursiveCharacterTextSplitter
  -> HuggingFaceEmbeddings
  -> FAISS vector store
  -> ConversationalRetrievalChain
  -> Claude answer with sources
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Anthropic key to `.env`:

```bash
ANTHROPIC_API_KEY=your_key_here
```

Run the app:

```bash
streamlit run app.py
```

## Testing

```bash
python -m py_compile app.py ui.py config.py rag_engine.py
pytest
```

The tests avoid external LLM calls and embedding downloads so they stay fast.

## Docker

```bash
docker build -t pdf-qa-engine .
docker run --env-file .env -p 8501:8501 pdf-qa-engine
```

## Kubernetes

Create a real secret from the example:

```bash
cp k8s/secret.example.yaml k8s/secret.yaml
```

Then replace `replace_me` with your real key and apply:

```bash
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## Resume Highlights

- Built a retrieval-augmented generation system for document Q&A using LangChain, FAISS, Hugging Face embeddings, and Claude.
- Added source-grounded answers with page-level citations for transparent AI responses.
- Containerized the app and prepared Kubernetes deployment manifests.
- Improved project quality with modular architecture, safe secret handling, exports, and tests.

## Future Improvements

- Persist FAISS indexes so large PDFs do not need to be reprocessed every session.
- Add multi-PDF collections and document-level filtering.
- Add evaluation data with expected answers and retrieval hit-rate metrics.
- Add authentication before deploying beyond a trusted local environment.
