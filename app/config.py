"""Runtime settings, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Embeddings: "huggingface" (sentence-transformers) or "hashing" (offline, no download)
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "huggingface"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    # Vector store: "pinecone" when a key is set, otherwise in-memory
    pinecone_api_key: str = field(default_factory=lambda: _env("PINECONE_API_KEY"))
    pinecone_index: str = field(default_factory=lambda: _env("PINECONE_INDEX", "knowledge-assistant"))

    # LLM: OpenAI-compatible chat model; without a key the app returns extractive answers
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))

    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.15")))
    # Load the sample policy documents at startup so the live demo works out of the box
    autoload_samples: bool = field(default_factory=lambda: _env("AUTOLOAD_SAMPLES", "true").lower() == "true")


settings = Settings()
