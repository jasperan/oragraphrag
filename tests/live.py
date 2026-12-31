"""Connection for the tests marked `oracle` / `llm`.

    OGR_TEST_PASSWORD   required
    OGR_TEST_DSN        default localhost:1521/FREEPDB1
    OGR_TEST_USER       default ORAGRAPH
    OGR_TEST_LLM        default ollama; oci_grok also works

These tests drop and rebuild the schema of that user. Give them a throwaway one.
"""

import os

import pytest
import yaml

from oragraphrag.config import Config

DIM = 384


def settings() -> dict:
    if not os.environ.get("OGR_TEST_PASSWORD"):
        pytest.skip("set OGR_TEST_PASSWORD (and OGR_TEST_DSN) to a throwaway database")
    return {
        "oracle": {
            "username": os.environ.get("OGR_TEST_USER", "ORAGRAPH"),
            "password": os.environ["OGR_TEST_PASSWORD"],
            "dsn": os.environ.get("OGR_TEST_DSN", "localhost:1521/FREEPDB1"),
        },
        "embeddings": {"provider": "oracle", "dim": DIM},
        "llm": {
            "provider": os.environ.get("OGR_TEST_LLM", "ollama"),
            "ollama": {"model": os.environ.get("OGR_TEST_OLLAMA_MODEL", "gemma3:4b")},
        },
    }


def config() -> Config:
    return Config(**settings())


def write_config(path, **sections) -> None:
    path.write_text(yaml.safe_dump({**settings(), **sections}))
