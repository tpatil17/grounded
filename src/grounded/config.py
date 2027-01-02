"""
config.py: every setting in one place.

Values come from, in order: environment variables, the .env file, the defaults
below. Any field can be overridden, for example: CHUNK_TOKENS=256 make ingest
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API keys. SecretStr prints as "**********", and snapshot() leaves them out.
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # Paths
    manifest_paths: list[Path] = [Path("data/manifest.json"), Path("data/manifest_financebench.json")]
    internal_manifest_path: Path = Path("data/manifest_internal.json")     # the fictional team notes
    acl_path: Path = Path("data/acl.json")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    suite_path: Path = Path("evals/suite/grounded_10k_v1.jsonl")
    smoke_path: Path = Path("evals/suite/smoke_v1.json")
    results_dir: Path = Path("evals/results")
    baseline_path: Path = Path("evals/baseline.json")

    # Ingestion. The Phase 1 path is PARSER=naive CHUNKER=fixed CHUNK_CONTEXT=off.
    parser: Literal["naive", "structured"] = "structured"
    chunker: Literal["fixed", "structure"] = "structure"     # structure = split on sections, tables on their own
    chunk_context: bool = True             # start each chunk with company, fiscal year and section
    parse_workers: int = 6
    chunk_tokens: int = 512
    chunk_overlap: int = 64
    chunk_tokenizer: str = "cl100k_base"   # the tokenizer of text-embedding-3-*
    table_max_tokens: int = 512            # structure chunker: larger tables are split by rows
    section_min_tokens: int = 128          # structure chunker: shorter sections join the next one
    parse_version: str = "v1"              # change it when the rules in parse_structured.py change

    # Docling (PDF tables and headings). Changing any of these means parsing every PDF again.
    docling_table_mode: Literal["accurate", "fast"] = "accurate"
    docling_device: str = "mps"            # layout model only; Docling runs the table model on the CPU
    docling_workers: int = 2               # processes, about 1.3 GB each
    docling_threads: int = 4               # per process
    docling_layout_repo: str = "docling-project/docling-layout-heron"
    docling_layout_revision: str = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
    docling_table_repo: str = "docling-project/docling-models"
    docling_table_revision: str = "fc0f2d45e2218ea24bce5045f58a389aed16dc23"

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_batch: int = 256
    embedding_tokens_per_minute: int = 900_000   # stay under the account limit of 1M

    # Retrieval
    qdrant_url: str = "http://localhost:6333"
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    retrieval_k: int = 10                  # how many chunks are ranked and scored
    generation_k: int = 5                  # how many of those the LLM reads
    candidate_k: int = 50                  # how deep hybrid fuses, and how many chunks the reranker reads
    rrf_k: int = 60                        # the constant in 1 / (k + rank)
    recall_token_budget: int = 2560        # eval only: 5 x 512, the text the answer model reads at baseline

    # Closer scores are a tie, ordered by chunk ID. BM25 needs more room: its float32 rounding noise
    # reaches 8e-6, while cosine scores are exact but sit much closer together.
    dense_tie: float = 1e-5
    sparse_tie: float = 3e-5

    # BM25. Changing the tokenizer or these values means a new sparse_version and a new `make ingest`.
    sparse_vector_name: str = "bm25"
    sparse_version: str = "bm25v1"
    acl_version: str = "acl1"              # how groups are stored on each point; older indexes have none
    bm25_k1: float = 1.2                   # how fast repeating a word stops adding score
    bm25_b: float = 0.75                   # how strongly long chunks are penalised

    # Reranker (local cross encoder)
    rerank: bool = True                    # RERANK=on | off; off with dense is Phase 1 retrieval
    rerank_model: str = "Alibaba-NLP/gte-reranker-modernbert-base"
    rerank_revision: str = "f7481e6055501a30fb19d090657df9ec1f79ab2c"
    rerank_device: str = "mps"             # Apple GPU; "cpu" elsewhere
    rerank_batch: int = 16
    rerank_show_id: bool = True            # show it the chunk ID, which names the company and year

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

    @model_validator(mode="after")
    def _structure_needs_the_structured_parser(self) -> Settings:
        if self.chunker == "structure" and self.parser != "structured":
            raise ValueError("CHUNKER=structure needs PARSER=structured")
        if self.chunk_context and self.chunker != "structure":
            raise ValueError("CHUNK_CONTEXT=on needs CHUNKER=structure, which knows each chunk's section")
        return self

    @property
    def chunk_set(self) -> str:
        """Names one way of parsing and chunking. The naive name is the one Phase 1 used."""
        sizes = f"{self.chunk_tokens}_{self.chunk_overlap}"
        if self.parser == "naive":
            return f"naive_{sizes}"
        name = f"structured-{self.parse_version}_{self.chunker}_{sizes}"
        if self.chunker == "structure":
            name += f"_t{self.table_max_tokens}_s{self.section_min_tokens}"
        return name + ("_context" if self.chunk_context else "")

    @property
    def index_name(self) -> str:
        """One collection per ingestion config, so ablations never overwrite each other."""
        return f"{self.chunk_set}_{self.embedding_model}_{self.sparse_version}_{self.acl_version}"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / f"chunks_{self.chunk_set}.jsonl"

    @property
    def notes_path(self) -> Path:
        """The internal notes' chunks, kept apart so the filings' file and its hash do not change."""
        return self.processed_dir / f"notes_{self.chunk_set}.jsonl"

    @property
    def docling_dir(self) -> Path:
        """Docling's full output, one JSON per PDF, so parsing can stop and resume."""
        return self.processed_dir / f"docling_{version('docling')}_{self.docling_table_mode}"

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
