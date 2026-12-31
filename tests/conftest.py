"""Test fixtures.

`env_no_oracle` runs autouse for every test so a developer with `OGR__*` or
`ORACLE_*` exported in their shell never accidentally picks up real config
when tests construct `Config()` or `Settings()` with defaults.

`offline_unless_live` keeps the default selection in memory: only tests marked
`oracle` or `llm` may open a network connection.
"""

import os
import socket

import pytest

from oragraphrag.config import Config


@pytest.fixture(autouse=True)
def env_no_oracle(monkeypatch):
    """Strip OGR__ and ORACLE_ env vars, and ignore ./.env, so config defaults are tested."""
    monkeypatch.setitem(Config.model_config, "env_file", None)
    for k in list(os.environ):
        if k.startswith("OGR__") or k.startswith("ORACLE_"):
            monkeypatch.delenv(k, raising=False)
    yield


@pytest.fixture(autouse=True)
def offline_unless_live(request, monkeypatch):
    """Fail any unmarked test that tries to reach a live Oracle, Ollama or OCI endpoint."""
    if request.node.get_closest_marker("oracle") or request.node.get_closest_marker("llm"):
        return

    def refuse(self, address, *args, **kwargs):
        raise AssertionError(
            f"test opened a network connection to {address!r}: stub the client, "
            "or mark the test `oracle` / `llm`"
        )

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
