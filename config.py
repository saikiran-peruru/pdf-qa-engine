import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    retriever_k: int = int(os.getenv("RETRIEVER_K", "4"))
    temperature: float = float(os.getenv("ANTHROPIC_TEMPERATURE", "0.2"))


def has_anthropic_key():
    return bool(os.getenv("ANTHROPIC_API_KEY"))
