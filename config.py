from dataclasses import dataclass

@dataclass
class AppConfig:
    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Optional reranker (requires FlagEmbedding package if you enable it)
    reranker: str | None = "BAAI/bge-reranker-base"
    # Vector DB directory
    vectordb_dir: str = "chroma_db"
    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120
    # Affect models
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    # Escalation threshold for UI highlighting
    escalation_threshold: float = 0.65
    # LLM backend (configured via LangChain)
    llm_backend: str = "openai"  # or "groq", "anthropic", etc.

CFG = AppConfig()
