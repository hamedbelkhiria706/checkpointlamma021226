import json
import re
from abc import ABC, abstractmethod
from typing import Any
import httpx
from .config import LLMConfig


class ProviderError(Exception):
    pass


def extract_json_payload(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cleaned.find(opener)
            end = cleaned.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    pass
    raise ProviderError(f"Model did not return valid JSON: {raw_text[:200]}")


class LLMProvider(ABC):
    def __init__(self, config: LLMConfig, client: httpx.AsyncClient | None = None):
        self.config = config
        self._external_client = client

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if self._external_client is not None:
            response = await self._external_client.post(
                url, json=payload, headers=headers, timeout=self.config.timeout
            )
        else:
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        if response.status_code >= 400:
            raise ProviderError(
                f"{self.config.provider} API error {response.status_code}: {response.text}"
            )
        return response.json()

    @abstractmethod
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        pass

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
    ) -> Any:
        raw = await self.complete(
            system_prompt,
            user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        return extract_json_payload(raw)


class OpenAIProvider(LLMProvider):
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        if not self.config.api_key:
            raise ProviderError("OpenAI provider requires an API key")
        url = f"{self.config.resolved_base_url()}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.config.resolved_model(),
            "temperature": self.config.temperature if temperature is None else temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = await self._post_json(url, payload, headers=headers)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected OpenAI response shape: {data}") from exc


class OllamaProvider(LLMProvider):
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.config.resolved_base_url()}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.resolved_model(),
            "stream": False,
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        data = await self._post_json(url, payload)
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"Unexpected Ollama response shape: {data}") from exc


class GeminiProvider(LLMProvider):
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        if not self.config.api_key:
            raise ProviderError("Gemini provider requires an API key")
        model = self.config.resolved_model()
        url = f"{self.config.resolved_base_url()}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.config.api_key,
            "Content-Type": "application/json",
        }
        generation_config: dict[str, Any] = {
            "temperature": self.config.temperature if temperature is None else temperature
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        data = await self._post_json(url, payload, headers=headers)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected Gemini response shape: {data}") from exc


PROVIDERS: dict[str, type[LLMProvider]] = {
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
    "gemini": GeminiProvider,
}


def create_provider(
    config: LLMConfig | None = None,
    client: httpx.AsyncClient | None = None,
) -> LLMProvider:
    cfg = config or LLMConfig.from_env()
    provider_cls = PROVIDERS.get(cfg.provider)
    if provider_cls is None:
        raise ProviderError(f"Unsupported provider: {cfg.provider}")
    return provider_cls(cfg, client=client)
