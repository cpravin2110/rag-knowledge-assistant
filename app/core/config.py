from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from environment variables or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "Enterprise Knowledge Assistant"
    APP_VERSION: str = "1.0.0"

    # LLM
    GOOGLE_API_KEY: str
    MODEL_NAME: str = "gemini-3.5-flash-lite"

    # Embeddings and storage
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    CHROMA_DB_PATH: str = "./chroma_db"
    DATA_DIRECTORY: str = "./data/uploaded_pdfs"

    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Retrieval
    TOP_K: int = 20
    RERANK_TOP_K: int = 5

    LOG_LEVEL: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()