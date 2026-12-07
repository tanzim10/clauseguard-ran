"""Application settings (scaffold). Values load from env / .env; no side effects."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration contract for later weeks."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    data_dir: str = "./data"
    artifacts_dir: str = "./artifacts"
    models_dir: str = "./models"

    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "oran_specs_nemotron_vl_2048"
    qdrant_distance: str = "Cosine"
    qdrant_upsert_batch_size: int = 128

    nvidia_embedding_model: str = "nvidia/nemotron-3-embed-1b"
    embedding_dimensions: int = 2048
    embedding_batch_size: int = 128
    openai_chat_model: str = "gpt-4o-mini"

    nvidia_api_key: str = ""
    # Comma-separated extra keys; generation retries the same model on the next key after a
    # transient error (429, 502-504, timeout, connection error). Never logged or recorded.
    nvidia_fallback_api_keys: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_cooldown_seconds: int = Field(default=30, ge=0)
    nvidia_timeout_seconds: float = Field(default=30.0, gt=0)

    # Reviewer providers for `cli.validate_rca` (OpenAI-compatible endpoints).
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openrouter_api_key: str = ""

    # Task 4.7 RCA generation. The scored base model is a lead decision; the budget is a
    # character placeholder until the SLM tokenizer is pinned (see rca/pipeline.py).
    rca_model_id: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    rca_context_budget_chars: int = Field(default=60_000, ge=1)
    # Reasoning models took 23-137 s per case in live runs; grounded_query keeps nvidia_timeout_seconds.
    rca_timeout_seconds: float = Field(default=240.0, gt=0)
    rca_max_tokens: int = Field(default=16384, ge=1)

    chunk_size_tokens: int = 512
    chunker_version: Literal["v1", "v2"] = "v2"
    retrieval_top_k: int = 8
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "dense"
    retrieval_release_manifest: str = ""
    retrieval_candidate_floor: int = Field(default=30, ge=1)
    raw_corpus_dir: str = "./data/corpus/raw"
    parsed_corpus_dir: str = "./data/corpus/parsed"

    local_llm_base_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    lora_adapter_path: str = "./models/lora-rca-v1"

    # Task 5: reviewed-incident demo. ``rca_live_slm_adapter_path`` empty means live_slm is
    # unavailable (no GPU configured) and /rca marks that mode "pending" instead of failing.
    scenarios_dir: str = "./data/scenarios"
    rca_live_llm_model_id: str = "nvidia/nemotron-3-ultra-550b-a55b"
    rca_live_slm_base_model: str = "Qwen/Qwen3.5-4B"
    rca_live_slm_adapter_path: str = ""


def nvidia_api_keys(settings: Settings) -> list[str]:
    """Primary key first, then fallback keys; blanks and duplicates dropped."""
    keys = [settings.nvidia_api_key, *settings.nvidia_fallback_api_keys.split(",")]
    return list(dict.fromkeys(key.strip() for key in keys if key.strip()))


def get_settings() -> Settings:
    """Return a Settings instance."""
    return Settings()
