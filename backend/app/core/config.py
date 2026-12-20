"""Application configuration and provider settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FinSight RAG"
    app_version: str = "1.0.0"

    # Providers: auto | local | gemini | openai
    llm_provider: str = "auto"
    embedding_provider: str = "auto"

    # Optional Cloud API keys
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "text-embedding-004"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Retrieval & Chunking defaults
    default_top_k: int = 5
    hybrid_alpha: float = 0.55
    abstention_threshold: float = 0.35
    chunk_size: int = 650
    chunk_overlap: int = 100

    # Paths
    sample_docs_dir: Path = ROOT_DIR / "sample_docs"
    storage_dir: Path = BACKEND_DIR / "storage"
    eval_dataset_path: Path = BACKEND_DIR / "eval" / "golden_dataset.json"

    @property
    def active_llm_provider(self) -> str:
        pref = self.llm_provider.lower().strip()
        if pref == "gemini" and self.gemini_api_key:
            return "gemini"
        if pref == "openai" and self.openai_api_key:
            return "openai"
        if pref == "local":
            return "local"
        # Auto mode
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "local"

    @property
    def active_embedding_provider(self) -> str:
        pref = self.embedding_provider.lower().strip()
        if pref == "gemini" and self.gemini_api_key:
            return "gemini"
        if pref == "openai" and self.openai_api_key:
            return "openai"
        if pref == "local":
            return "local"
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "local"


# Estimated USD per 1M tokens for FinOps telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "local": (0.0, 0.0),
    "gemini": (0.10, 0.40),   # Gemini 2.0 Flash
    "openai": (0.15, 0.60),   # GPT-4o-mini
}


def estimate_cost_usd(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(provider, (0.0, 0.0))
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 6)


settings = Settings()
