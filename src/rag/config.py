from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["anthropic", "openai", "gemini", "ollama"] = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str | None = None  # embedded Qdrant on disk (single-container deploys); overrides qdrant_url
    collection: str = "enterprise_docs"
    image_dir: str = "data/images"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    clip_text_model: str = "Qdrant/clip-ViT-B-32-text"
    clip_image_model: str = "Qdrant/clip-ViT-B-32-vision"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "BAAI/bge-reranker-base"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 6
    candidate_k: int = 20  # retrieved before reranking
    use_hybrid: bool = True  # dense + BM25; False = dense only (for ablations)
    use_reranker: bool = True
    rewrite_queries: bool = True  # turn follow-ups into standalone questions
    max_images_in_prompt: int = 3
    caption_images: bool = True
    max_output_tokens: int = 1024
    enable_audio: bool = False

    # Public demo safeguards
    demo_mode: bool = False  # preload the sample corpus, disable uploads
    rate_limit_per_ip: int = 10  # questions per IP per hour
    daily_question_cap: int = 300  # questions per day across all users
    max_question_chars: int = 500
    whisper_model: str = "base"


@lru_cache
def get_settings() -> Settings:
    return Settings()
