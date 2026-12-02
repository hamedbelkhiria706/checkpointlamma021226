import json
from typing import TypeVar
from pydantic import BaseModel
from .config import LLMConfig
from .providers import LLMProvider, create_provider
from .schemas import (
    ContentEditRequest,
    ContentEditResponse,
    ContentGenerateRequest,
    ContentGenerateResponse,
    ContentIdeateRequest,
    ContentIdeateResponse,
    ContentSummarizeRequest,
    ContentSummarizeResponse,
    CustomerServiceRequest,
    CustomerServiceResponse,
    ModerationRequest,
    ModerationResponse,
    SEOAuditRequest,
    SEOAuditResponse,
    SEOKeywordsRequest,
    SEOKeywordsResponse,
    SEOMetadataRequest,
    SEOMetadataResponse,
    SentimentBatchRequest,
    SentimentBatchResponse,
    SentimentRequest,
    SentimentResponse,
    TranslationRequest,
    TranslationResponse,
)

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class BaseLLMService:
    def __init__(self, provider: LLMProvider):
        self.provider = provider

    async def _run_structured(
        self,
        system_prompt: str,
        payload: BaseModel,
        response_model: type[ResponseModelT],
        temperature: float | None = None,
    ) -> ResponseModelT:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt}\n"
            f"Respond strictly with valid JSON matching this JSON schema:\n{schema_json}"
        )
        user_prompt = json.dumps(payload.model_dump(exclude_none=True), ensure_ascii=False)
        data = await self.provider.complete_json(
            full_system,
            user_prompt,
            temperature=temperature,
        )
        return response_model.model_validate(data)


class ContentService(BaseLLMService):
    async def generate(self, request: ContentGenerateRequest) -> ContentGenerateResponse:
        return await self._run_structured(
            "You are a business content writer creating polished, audience-tailored copy.",
            request,
            ContentGenerateResponse,
            temperature=0.6,
        )

    async def edit(self, request: ContentEditRequest) -> ContentEditResponse:
        return await self._run_structured(
            "You are an editor fixing grammar, spelling, clarity, and style while offering alternative phrasings.",
            request,
            ContentEditResponse,
            temperature=0.2,
        )

    async def ideate(self, request: ContentIdeateRequest) -> ContentIdeateResponse:
        return await self._run_structured(
            "You are a content strategist generating original content ideas and structured outlines.",
            request,
            ContentIdeateResponse,
            temperature=0.7,
        )

    async def summarize(self, request: ContentSummarizeRequest) -> ContentSummarizeResponse:
        return await self._run_structured(
            "You are an executive assistant producing concise, accurate summaries and key takeaways.",
            request,
            ContentSummarizeResponse,
            temperature=0.2,
        )


class SEOService(BaseLLMService):
    async def suggest_keywords(self, request: SEOKeywordsRequest) -> SEOKeywordsResponse:
        return await self._run_structured(
            "You are an SEO specialist generating primary, long-tail, search-intent, and voice-search keywords.",
            request,
            SEOKeywordsResponse,
            temperature=0.3,
        )

    async def optimize_metadata(self, request: SEOMetadataRequest) -> SEOMetadataResponse:
        return await self._run_structured(
            "You are an SEO specialist crafting click-worthy meta titles, descriptions, tags, slugs, and heading structures.",
            request,
            SEOMetadataResponse,
            temperature=0.3,
        )

    async def audit(self, request: SEOAuditRequest) -> SEOAuditResponse:
        return await self._run_structured(
            "You are a technical SEO auditor evaluating crawlability, indexability, URL structure, mobile readiness, and speed.",
            request,
            SEOAuditResponse,
            temperature=0.1,
        )


class ModerationService(BaseLLMService):
    async def moderate(self, request: ModerationRequest) -> ModerationResponse:
        result = await self._run_structured(
            "You are an automated content moderator detecting offensive language, hate speech, threats, fake news, and spam.",
            request,
            ModerationResponse,
            temperature=0.0,
        )
        if result.flagged and result.confidence >= request.auto_remove_threshold:
            result.action = "auto_remove"
        elif result.flagged and result.action == "approve":
            result.action = "flag_for_review"
        return result


class SentimentService(BaseLLMService):
    async def analyze(self, request: SentimentRequest) -> SentimentResponse:
        return await self._run_structured(
            "You are a sentiment analyst detecting polarity, emotional nuance, sarcasm, irony, and figurative language.",
            request,
            SentimentResponse,
            temperature=0.1,
        )

    async def analyze_batch(self, request: SentimentBatchRequest) -> SentimentBatchResponse:
        results = [
            await self.analyze(
                SentimentRequest(text=text, include_nuance=request.include_nuance)
            )
            for text in request.texts
        ]
        counts: dict[str, int] = {}
        for item in results:
            counts[item.label] = counts.get(item.label, 0) + 1
        avg_polarity = sum(item.polarity_score for item in results) / len(results)
        return SentimentBatchResponse(
            results=results,
            overall_polarity=round(avg_polarity, 4),
            counts=counts,
        )


class CustomerService(BaseLLMService):
    _MODE_GUIDANCE = {
        "chatbot": "Respond concisely to customer inquiries, provide troubleshooting steps, and escalate complex cases.",
        "voice_assistant": "Write natural, spoken-friendly responses suited for voice playback without visual clutter.",
        "sales_assistant": "Engage warmly, answer product questions, recommend relevant items from the catalog, and guide the purchase.",
    }

    async def respond(self, request: CustomerServiceRequest) -> CustomerServiceResponse:
        guidance = self._MODE_GUIDANCE[request.mode]
        return await self._run_structured(
            f"You are a customer service AI operating in {request.mode} mode. {guidance}",
            request,
            CustomerServiceResponse,
            temperature=0.4,
        )


class TranslationService(BaseLLMService):
    async def translate(self, request: TranslationRequest) -> TranslationResponse:
        return await self._run_structured(
            "You are a domain-aware translator preserving jargon, glossary terms, and real-time conversational fluency when requested.",
            request,
            TranslationResponse,
            temperature=0.1,
        )


class BusinessLLMToolkit:
    def __init__(
        self,
        config: LLMConfig | None = None,
        provider: LLMProvider | None = None,
    ):
        self.provider = provider or create_provider(config)
        self.content = ContentService(self.provider)
        self.seo = SEOService(self.provider)
        self.moderation = ModerationService(self.provider)
        self.sentiment = SentimentService(self.provider)
        self.customer_service = CustomerService(self.provider)
        self.translation = TranslationService(self.provider)
