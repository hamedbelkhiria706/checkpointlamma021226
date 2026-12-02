import json
import httpx
import pytest
from llm_suite.config import LLMConfig
from llm_suite.providers import (
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
    create_provider,
    extract_json_payload,
)


def _mock_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    cfg = LLMConfig.from_env()
    assert cfg.provider == "openai"
    assert cfg.api_key == "sk-test"
    assert cfg.resolved_model() == "gpt-4o"


def test_extract_json_payload_handles_fences_and_surrounding_text():
    assert extract_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_payload('Result:\n{"ok": true}\nDone') == {"ok": true}
    with pytest.raises(ProviderError):
        extract_json_payload("not json at all")


async def test_openai_provider_request_and_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"status": "ok"}'}}]},
        )

    cfg = LLMConfig(provider="openai", api_key="sk-123", model="gpt-4o-mini")
    async with _mock_client(handler) as client:
        provider = create_provider(cfg, client=client)
        assert isinstance(provider, OpenAIProvider)
        data = await provider.complete_json("sys", "usr")
    assert data == {"status": "ok"}
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-123"
    assert captured["body"]["response_format"] == {"type": "json_object"}


async def test_ollama_provider_request_and_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"message": {"content": '{"reply": "hello"}'}},
        )

    cfg = LLMConfig(provider="ollama", model="llama3.2", base_url="http://localhost:11434/")
    async with _mock_client(handler) as client:
        provider = create_provider(cfg, client=client)
        assert isinstance(provider, OllamaProvider)
        data = await provider.complete_json("sys", "usr")
    assert data == {"reply": "hello"}
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["format"] == "json"
    assert captured["body"]["stream"] is False


async def test_gemini_provider_request_and_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"score": 95}'}]}}]},
        )

    cfg = LLMConfig(provider="gemini", api_key="gm-key", model="gemini-2.5-flash")
    async with _mock_client(handler) as client:
        provider = create_provider(cfg, client=client)
        assert isinstance(provider, GeminiProvider)
        data = await provider.complete_json("sys", "usr")
    assert data == {"score": 95}
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["key"] == "gm-key"
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"


async def test_provider_raises_on_http_error_or_missing_key():
    with pytest.raises(ProviderError):
        await OpenAIProvider(LLMConfig(provider="openai")).complete("s", "u")

    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream failure")

    async with _mock_client(error_handler) as client:
        provider = OllamaProvider(LLMConfig(provider="ollama"), client=client)
        with pytest.raises(ProviderError):
            await provider.complete("s", "u")
