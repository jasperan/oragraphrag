"""Configuration loading: defaults < config.yaml < .env < env vars."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class ConfigError(ValueError):
    """The config file cannot be used as written."""


class _Section(BaseModel):
    """A misspelled setting is an error, not a silent default."""

    model_config = ConfigDict(extra="forbid")


class OciGrokConfig(_Section):
    compartment_ocid: str = ""
    model: str = "xai.grok-4.3"
    region: str = "us-chicago-1"


class OllamaConfig(_Section):
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:35b-a3b"


class MuseGlimmerConfig(_Section):
    """Local Muse-Glimmer server (ExLlamaV3 through TabbyAPI, OpenAI-compatible)."""

    base_url: str = "http://127.0.0.1:8020/v1"
    model: str = "muse-glimmer"
    max_tokens: int = 4096
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "low"
    request_timeout_s: float = 600.0


class LlmConfig(_Section):
    provider: Literal["oci_grok", "ollama", "muse_glimmer"] = "oci_grok"
    oci_grok: OciGrokConfig = Field(default_factory=OciGrokConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    muse_glimmer: MuseGlimmerConfig = Field(default_factory=MuseGlimmerConfig)
    fallback_on_outage: bool = False
    request_timeout_s: float = 180.0
    max_retries: int = 5


class OracleEmbedConfig(_Section):
    model: str = "ALL_MINILM_L12_V2"


class OllamaEmbedConfig(_Section):
    """Ollama embedding-specific model, distinct from the chat model in LlmConfig."""

    model: str = "nomic-embed-text"


class EmbeddingsConfig(_Section):
    provider: Literal["oracle", "ollama", "sentence_transformers"] = "oracle"
    oracle: OracleEmbedConfig = Field(default_factory=OracleEmbedConfig)
    ollama: OllamaEmbedConfig = Field(default_factory=OllamaEmbedConfig)
    dim: int = 384


class OracleConfig(_Section):
    username: str = "ORAGRAPH"
    password: str = ""
    dsn: str = "localhost:1521/FREEPDB1"
    # hnsw lives in vector memory (install.sh sets vector_memory_size); an index that does
    # not fit there is built as ivf, which lives on disk.
    vector_index: Literal["hnsw", "ivf"] = "hnsw"
    pool_min: int = 1
    pool_max: int = 8


class AmplitudeConfig(_Section):
    alpha: float = 8.0
    beta: float = 0.0


class PageRankConfig(_Section):
    damping: float = 0.85
    top_m_entities: int = 20


class RetrievalConfig(_Section):
    seed_k_entities: int = 8
    seed_k_propositions: int = 16
    max_subgraph_edges: int = 2048
    amplitude: AmplitudeConfig = Field(default_factory=AmplitudeConfig)
    pagerank: PageRankConfig = Field(default_factory=PageRankConfig)


class AnswerConfig(_Section):
    token_budget: int = 4000
    # Source passages behind the best propositions, given to the LLM with them.
    max_passages: int = 5


class IngestConfig(_Section):
    span_max_tokens: int = 1200
    section_overlap_tokens: int = 100
    extract_concurrency: int = 8


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OGR__",
        env_nested_delimiter="__",
        case_sensitive=False,
        env_file=".env",
        extra="ignore",
    )

    llm: LlmConfig = Field(default_factory=LlmConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment outranks init kwargs (which carry config.yaml), so a config file
        # found in the working directory can never override what the operator exported.
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load config from a YAML file. None-valued sections fall back to defaults."""
        data = yaml.safe_load(Path(path).read_text()) or {}
        data = {k: v for k, v in data.items() if v is not None}
        unknown = sorted(set(data) - set(cls.model_fields))
        if unknown:
            raise ConfigError(f"unknown section in {path}: {', '.join(unknown)}")
        return cls(**data)
