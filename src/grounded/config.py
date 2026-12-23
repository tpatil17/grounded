"""
config.py: every setting in one place.

Values come from, in order: environment variables, the .env file, the defaults
below. Any field can be overridden, for example: CHUNK_TOKENS=256 make ingest
"""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API keys. SecretStr prints as "**********", and snapshot() leaves them out.
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # Paths
    manifest_paths: list[Path] = [Path("data/manifest.json"), Path("data/manifest_financebench.json")]
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    suite_path: Path = Path("evals/suite/grounded_10k_v1.jsonl")
    smoke_path: Path = Path("evals/suite/smoke_v1.json")
    results_dir: Path = Path("evals/results")
    baseline_path: Path = Path("evals/baseline.json")

    # Ingestion
    parser: str = "naive"
    parse_workers: int = 6
    chunk_tokens: int = 512
    chunk_overlap: int = 64
    chunk_tokenizer: str = "cl100k_base"   # the tokenizer of text-embedding-3-*

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_batch: int = 256
    embedding_tokens_per_minute: int = 900_000   # stay under the account limit of 1M

    # Retrieval
    qdrant_url: str = "http://localhost:6333"
    retrieval_mode: str = "dense"
    retrieval_k: int = 10                  # how many chunks are ranked and scored
    generation_k: int = 5                  # how many of those the LLM reads

    # Answers
    answer_model: str = "gpt-6-luna"
    answer_effort: str = "low"
    answer_service_tier: str = "default"   # "flex" is half price but was often unavailable
    answer_max_tokens: int = 4000          # includes hidden reasoning tokens

    # Judge
    judge_model: str = "claude-haiku-5-5"
    judge_effort: str = "low"
    judge_prompt_path: Path = Path("evals/judge/judge_prompt_v1.md")
    judge_max_tokens: int = 4000

    llm_workers: int = 6
    llm_timeout_s: float = 600.0           # flex requests can queue for minutes
    llm_max_retries: int = 8

    # USD per 1M tokens (input, output), checked December 2026
    prices: dict[str, tuple[float, float]] = {
        "text-embedding-3-small": (0.02, 0.0),
        "gpt-6-luna": (0.10, 0.50),
        "gpt-6-luna:flex": (0.05, 0.25),
        "claude-haiku-5-5": (0.10, 0.50),
    }

    @property
    def index_name(self) -> str:
        """One collection per ingestion config, so ablations never overwrite each other."""
        return f"{self.parser}_{self.chunk_tokens}_{self.chunk_overlap}_{self.embedding_model}"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / f"chunks_{self.parser}_{self.chunk_tokens}_{self.chunk_overlap}.jsonl"

    def cost(self, model: str, input_tokens: int, output_tokens: int = 0, tier: str = "") -> float:
        key = f"{model}:{tier}" if f"{model}:{tier}" in self.prices else model
        if key not in self.prices:
            raise KeyError(f"No price for {model}. Add it to `prices` in config.py.")
        price_in, price_out = self.prices[key]
        return (input_tokens * price_in + output_tokens * price_out) / 1e6

    def snapshot(self) -> dict:
        """The settings saved with every eval run. Never includes the API keys."""
        return self.model_dump(mode="json", exclude={"openai_api_key", "anthropic_api_key"})


settings = Settings()
