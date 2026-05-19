"""
config/settings.py
──────────────────
Central configuration. All values from .env file.

LLM        : Google Gemini (free tier)
Embeddings : sentence-transformers all-MiniLM-L6-v2 (local, free)
Vector DB  : Chroma (local, free)
Graph DB   : Neo4j (local Docker, free)
"""

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # ── Google Gemini (LLM only) ───────────────────────────────────────────────
    google_api_key: str = Field(..., env="GOOGLE_API_KEY")
    gemini_model: str = Field("gemini-2.5-pro-preview-05-06", env="GEMINI_MODEL")
    gemini_mini_model: str = Field("gemini-2.5-flash", env="GEMINI_MINI_MODEL")

    # ── Neo4j ─────────────────────────────────────────────────────────────────
    neo4j_uri: str = Field("bolt://localhost:7687", env="NEO4J_URI")
    neo4j_username: str = Field("neo4j", env="NEO4J_USERNAME")
    neo4j_password: str = Field("password", env="NEO4J_PASSWORD")

    # ── Chroma (local, free) ──────────────────────────────────────────────────
    chroma_persist_dir: str = Field("./data/chroma_db", env="CHROMA_PERSIST_DIR")

    # ── Optional ──────────────────────────────────────────────────────────────
    postgres_uri: str | None = Field(None, env="POSTGRES_URI")
    tavily_api_key: str | None = Field(None, env="TAVILY_API_KEY")
    langchain_api_key: str | None = Field(None, env="LANGCHAIN_API_KEY")
    langchain_tracing_v2: bool = Field(False, env="LANGCHAIN_TRACING_V2")
    langchain_project: str = Field("agentic-graphrag", env="LANGCHAIN_PROJECT")

    # ── App behaviour ─────────────────────────────────────────────────────────
    log_level: str = Field("INFO", env="LOG_LEVEL")
    max_iterations: int = Field(4, env="MAX_ITERATIONS")
    confidence_threshold: float = Field(0.75, env="CONFIDENCE_THRESHOLD")
    top_k_vector: int = Field(5, env="TOP_K_VECTOR")
    top_k_graph: int = Field(5, env="TOP_K_GRAPH")
    top_k_rerank: int = Field(8, env="TOP_K_RERANK")

    @property
    def use_web_fallback(self) -> bool:
        return self.tavily_api_key is not None

    @property
    def use_postgres_checkpointer(self) -> bool:
        return self.postgres_uri is not None

    @field_validator("confidence_threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
