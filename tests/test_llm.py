import json
from typing import Any

import pytest

from oragraphrag.config import Config
from oragraphrag.llm import LLM, LLMConfigError, MuseGlimmerBackend, OllamaBackend


class _StubResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class _StubHttpClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        return _StubResponse(self.payload)


class _StubHttpClientCapturingKwargs:
    """Like _StubHttpClient but exposes the full kwargs of the last call."""

    def __init__(self, payload):
        self.payload = payload
        self.last_kwargs: dict[str, Any] = {}

    async def post(self, url, **kwargs):
        self.last_kwargs = {"url": url, **kwargs}
        return _StubResponse(self.payload)


@pytest.mark.asyncio
async def test_ollama_complete_returns_text():
    cfg = Config()
    cfg.llm.provider = "ollama"
    client = _StubHttpClient({"message": {"content": "hello"}})
    backend = OllamaBackend(cfg.llm.ollama, cfg.llm.request_timeout_s, http=client)
    out = await backend.complete("prompt")
    assert out == "hello"
    assert client.calls[0][0].endswith("/api/chat")


@pytest.mark.asyncio
async def test_ollama_complete_returns_json_when_schema_given():
    cfg = Config()
    cfg.llm.provider = "ollama"
    client = _StubHttpClient({"message": {"content": json.dumps({"x": 1})}})
    backend = OllamaBackend(cfg.llm.ollama, cfg.llm.request_timeout_s, http=client)
    out = await backend.complete("prompt", schema={"type": "object"})
    assert out == {"x": 1}
    _, payload = client.calls[0]
    assert payload["format"] == "json"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.0


@pytest.mark.asyncio
async def test_llm_routes_to_configured_provider():
    cfg = Config()
    cfg.llm.provider = "ollama"
    client = _StubHttpClient({"message": {"content": "ok"}})
    llm = LLM(cfg, http=client)
    assert await llm.complete("p") == "ok"


@pytest.mark.asyncio
async def test_ollama_passes_configured_timeout_to_post():
    cfg = Config()
    cfg.llm.provider = "ollama"
    cfg.llm.request_timeout_s = 12.5
    client = _StubHttpClientCapturingKwargs({"message": {"content": "x"}})
    backend = OllamaBackend(cfg.llm.ollama, cfg.llm.request_timeout_s, http=client)
    await backend.complete("p")
    assert client.last_kwargs.get("timeout") == 12.5


def _muse_reply(content, finish_reason="stop"):
    return {
        "choices": [
            {
                "message": {"content": content, "reasoning_content": "thinking..."},
                "finish_reason": finish_reason,
            }
        ]
    }


@pytest.mark.asyncio
async def test_muse_glimmer_complete_returns_text_and_sends_preset():
    cfg = Config()
    cfg.llm.provider = "muse_glimmer"
    client = _StubHttpClientCapturingKwargs(_muse_reply("hello"))
    backend = MuseGlimmerBackend(cfg.llm.muse_glimmer, http=client)
    out = await backend.complete("prompt", temperature=0.7)
    assert out == "hello"
    kw = client.last_kwargs
    assert kw["url"] == "http://127.0.0.1:8020/v1/chat/completions"
    assert kw["timeout"] == 600.0
    payload = kw["json"]
    assert payload["model"] == "muse-glimmer"
    assert payload["max_tokens"] == 4096
    assert payload["reasoning_effort"] == "low"
    assert payload["stream"] is False
    assert "temperature" not in payload
    assert "response_format" not in payload


@pytest.mark.asyncio
async def test_muse_glimmer_schema_uses_json_schema_and_parses_fenced_json():
    cfg = Config()
    cfg.llm.provider = "muse_glimmer"
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
    client = _StubHttpClientCapturingKwargs(
        _muse_reply('```json\n{"answer": 42}\n```')
    )
    backend = MuseGlimmerBackend(cfg.llm.muse_glimmer, http=client)
    out = await backend.complete("prompt", schema=schema)
    assert out == {"answer": 42}
    rf = client.last_kwargs["json"]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"] == schema


class _CountingStubHttpClient:
    def __init__(self, payload):
        self.payload = payload
        self.count = 0

    async def post(self, url, json=None, timeout=None):
        self.count += 1
        return _StubResponse(self.payload)


@pytest.mark.asyncio
async def test_muse_glimmer_null_content_on_length_is_clear_and_not_retried():
    cfg = Config()
    cfg.llm.provider = "muse_glimmer"
    cfg.llm.muse_glimmer.max_tokens = 16
    client = _CountingStubHttpClient(_muse_reply(None, finish_reason="length"))
    llm = LLM(cfg, http=client)
    with pytest.raises(LLMConfigError) as excinfo:
        await llm.complete("prompt")
    assert "finish_reason=length" in str(excinfo.value)
    assert "16" in str(excinfo.value)
    assert client.count == 1


@pytest.mark.asyncio
async def test_llm_routes_to_muse_glimmer_provider():
    cfg = Config()
    cfg.llm.provider = "muse_glimmer"
    client = _StubHttpClient(_muse_reply("ok"))
    llm = LLM(cfg, http=client)
    assert await llm.complete("p") == "ok"
    assert client.calls[0][0].endswith("/v1/chat/completions")


@pytest.mark.asyncio
async def test_muse_glimmer_non_json_with_schema_is_an_error():
    cfg = Config()
    cfg.llm.provider = "muse_glimmer"
    cfg.llm.max_retries = 1
    client = _StubHttpClient(_muse_reply("not json"))
    llm = LLM(cfg, http=client)
    with pytest.raises(Exception) as excinfo:
        await llm.complete("p", schema={"type": "object"})
    assert "non-JSON" in str(excinfo.value)


@pytest.mark.asyncio
async def test_llm_context_manager_closes_owned_client():
    cfg = Config()
    cfg.llm.provider = "ollama"
    client = _StubHttpClient({"message": {"content": "ok"}})
    async with LLM(cfg, http=client) as llm:
        await llm.complete("p")
    # The injected stub is NOT owned, so aclose should not have been invoked
    # against a missing aclose method — test passes by not raising.
