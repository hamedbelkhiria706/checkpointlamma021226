import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

ProviderName = Literal["openai", "ollama", "gemini"]

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
    "gemini": "gemini-2.5-flash",
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}


class LLMConfig(BaseModel):
    provider: ProviderName = "ollama"
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    timeout: float = Field(default=60.0, gt=0.0)

    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]

    def resolved_base_url(self) -> str:
        return (self.base_url or DEFAULT_BASE_URLS[self.provider]).rstrip("/")

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        if provider not in DEFAULT_MODELS:
            provider = "ollama"
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            if provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
            elif provider == "gemini":
                api_key = os.getenv("GEMINI_API_KEY")
        return cls(
            provider=provider,
            model=os.getenv("LLM_MODEL") or None,
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL") or None,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
            timeout=float(os.getenv("LLM_TIMEOUT", "60.0")),
        )
