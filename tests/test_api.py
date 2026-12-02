import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
from llm_suite import BusinessLLMToolkit, LLMConfig, create_app, router
from llm_suite.providers import LLMProvider


class APITestProvider(LLMProvider):
    def __init__(self, payload: dict):
        super().__init__(LLMConfig(provider="ollama", model="llama3.2"))
        self.payload = payload

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        return json.dumps(self.payload)


def test_health_and_endpoints():
    provider = APITestProvider(
        {
            "label": "positive",
            "polarity_score": 0.9,
            "intensity": "high",
            "nuances": ["delight"],
            "figurative_language_detected": [],
            "explanation": "Positive review",
        }
    )
    app = create_app(provider=provider)
    client = TestClient(app)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "provider": "ollama", "model": "llama3.2"}

    sentiment = client.post("/api/v1/sentiment/analyze", json={"text": "Amazing product!"})
    assert sentiment.status_code == 200
    assert sentiment.json()["label"] == "positive"


def test_router_mounts_into_existing_app():
    provider = APITestProvider(
        {
            "translated_text": "Bonjour",
            "detected_source_language": "English",
            "target_language": "French",
            "domain_terms_applied": {},
            "mode": "realtime_spoken",
        }
    )
    host_app = FastAPI()
    host_app.state.llm_toolkit = BusinessLLMToolkit(provider=provider)
    host_app.include_router(router)
    client = TestClient(host_app)

    resp = client.post(
        "/api/v1/translation/translate",
        json={"text": "Hello", "target_language": "French", "mode": "realtime_spoken"},
    )
    assert resp.status_code == 200
    assert resp.json()["translated_text"] == "Bonjour"
