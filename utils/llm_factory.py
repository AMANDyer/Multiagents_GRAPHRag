"""
utils/llm_factory.py
────────────────────
LLM  : Google Gemini via langchain-google-genai (free tier)
Embed: sentence-transformers all-MiniLM-L6-v2 (local, free, no API needed)

Why not Google embeddings?
  langchain-google-genai v4+ uses the new google-genai SDK which calls the
  v1beta API endpoint. The free embedding models (text-embedding-004,
  gemini-embedding-2-preview) are NOT available on v1beta — they return 404.
  sentence-transformers runs entirely locally after a one-time model download,
  has no API limits, and works perfectly with Chroma.
"""

from functools import lru_cache
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import get_settings
from utils.logger import logger


@lru_cache(maxsize=2)
def get_llm(model_size: str = "full", temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """
    Returns a cached Gemini chat model.
    model_size='full' → gemini-2.5-pro-preview-05-06  (best, use for synthesis)
    model_size='mini' → gemini-2.5-flash               (fast, use for planner/critic)
    """
    settings = get_settings()
    model_name = settings.gemini_model if model_size == "full" else settings.gemini_mini_model
    logger.debug(f"Creating LLM: {model_name} | temp={temperature}")
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=settings.google_api_key,
        convert_system_message_to_human=True,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Returns cached sentence-transformers embeddings.
    Model : all-MiniLM-L6-v2 (22MB, downloads once, runs locally forever)
    Dim   : 384
    Free  : yes — no API key, no rate limits, no internet after first download
    """
    logger.info("Loading sentence-transformers embeddings (all-MiniLM-L6-v2)...")
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
