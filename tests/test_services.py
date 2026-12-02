import json
from llm_suite.config import LLMConfig
from llm_suite.providers import LLMProvider
from llm_suite.schemas import (
    ChatTurn,
    ContentEditRequest,
    ContentGenerateRequest,
    ContentIdeateRequest,
    ContentSummarizeRequest,
    CustomerServiceRequest,
    ModerationRequest,
    SEOAuditRequest,
    SEOKeywordsRequest,
    SEOMetadataRequest,
    SentimentBatchRequest,
    SentimentRequest,
    TranslationRequest,
)
from llm_suite.services import BusinessLLMToolkit


class StubProvider(LLMProvider):
    def __init__(self, responses: list[dict]):
        super().__init__(LLMConfig(provider="ollama"))
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "json_mode": json_mode,
            }
        )
        return json.dumps(self.responses.pop(0))


async def test_content_service_methods():
    provider = StubProvider(
        [
            {
                "title": "Launch Post",
                "content": "Body text",
                "content_format": "blog_post",
                "key_points": ["Point A"],
            },
            {
                "edited_text": "Polished text",
                "corrections": ["Fixed comma"],
                "alternative_phrasings": ["Cleaner phrasing"],
            },
            {
                "ideas": [
                    {
                        "title": "AI Trends",
                        "angle": "Practical ROI",
                        "outline": ["Intro", "Case study"],
                    }
                ]
            },
            {
                "summary": "Short executive summary",
                "key_takeaways": ["Takeaway 1"],
            },
        ]
    )
    toolkit = BusinessLLMToolkit(provider=provider)

    gen = await toolkit.content.generate(ContentGenerateRequest(topic="AI Launch"))
    assert gen.title == "Launch Post"

    edited = await toolkit.content.edit(ContentEditRequest(text="raw text"))
    assert edited.edited_text == "Polished text"

    ideas = await toolkit.content.ideate(ContentIdeateRequest(topic="AI"))
    assert len(ideas.ideas) == 1

    summary = await toolkit.content.summarize(ContentSummarizeRequest(text="long doc"))
    assert summary.summary == "Short executive summary"


async def test_seo_service_methods():
    provider = StubProvider(
        [
            {
                "primary_keywords": ["b2b crm"],
                "long_tail_keywords": ["best b2b crm for startups"],
                "common_search_queries": ["how to choose crm"],
                "voice_search_queries": ["what is the best crm for small teams"],
                "related_terms": ["pipeline"],
                "trending_topics": ["ai crm"],
            },
            {
                "meta_title": "Best B2B CRM",
                "meta_description": "Compare top B2B CRM tools.",
                "tags": ["crm", "b2b"],
                "url_slug": "best-b2b-crm",
                "heading_suggestions": ["H1: Best B2B CRM"],
            },
            {
                "score": 88,
                "crawlability_notes": ["robots.txt allows indexing"],
                "url_structure_notes": ["Clean slug"],
                "technical_issues": ["Large hero image"],
                "recommendations": ["Compress images"],
            },
        ]
    )
    toolkit = BusinessLLMToolkit(provider=provider)

    kw = await toolkit.seo.suggest_keywords(SEOKeywordsRequest(topic="CRM"))
    assert "b2b crm" in kw.primary_keywords

    meta = await toolkit.seo.optimize_metadata(
        SEOMetadataRequest(title="CRM Guide", content="Content body")
    )
    assert meta.url_slug == "best-b2b-crm"

    audit = await toolkit.seo.audit(
        SEOAuditRequest(url="https://example.com/crm", content_or_html="<h1>CRM</h1>")
    )
    assert audit.score == 88


async def test_moderation_auto_remove_threshold_enforcement():
    provider = StubProvider(
        [
            {
                "flagged": True,
                "action": "flag_for_review",
                "severity": "high",
                "categories": ["hate_speech"],
                "confidence": 0.92,
                "requires_human_review": False,
                "explanation": "Severe violation",
            }
        ]
    )
    toolkit = BusinessLLMToolkit(provider=provider)
    res = await toolkit.moderation.moderate(
        ModerationRequest(text="bad text", auto_remove_threshold=0.85)
    )
    assert res.action == "auto_remove"


async def test_sentiment_batch_aggregation():
    provider = StubProvider(
        [
            {
                "label": "positive",
                "polarity_score": 0.8,
                "intensity": "high",
                "nuances": ["enthusiasm"],
                "figurative_language_detected": [],
                "explanation": "Clearly happy",
            },
            {
                "label": "negative",
                "polarity_score": -0.4,
                "intensity": "medium",
                "nuances": ["sarcasm"],
                "figurative_language_detected": ["sarcasm"],
                "explanation": "Sarcastic praise",
            },
        ]
    )
    toolkit = BusinessLLMToolkit(provider=provider)
    batch = await toolkit.sentiment.analyze_batch(
        SentimentBatchRequest(texts=["Love it!", "Yeah, great service..."])
    )
    assert batch.overall_polarity == 0.2
    assert batch.counts == {"positive": 1, "negative": 1}


async def test_customer_service_and_translation():
    provider = StubProvider(
        [
            {
                "reply": "Try Pro Plan X.",
                "mode": "sales_assistant",
                "troubleshooting_steps": [],
                "product_recommendations": ["Pro Plan X"],
                "suggested_actions": ["Open pricing"],
                "escalate_to_human": False,
            },
            {
                "translated_text": "Contrat de niveau de service",
                "detected_source_language": "English",
                "target_language": "French",
                "domain_terms_applied": {"SLA": "Contrat de niveau de service"},
                "mode": "written",
            },
        ]
    )
    toolkit = BusinessLLMToolkit(provider=provider)

    cs = await toolkit.customer_service.respond(
        CustomerServiceRequest(
            message="Which plan fits 50 seats?",
            mode="sales_assistant",
            history=[ChatTurn(role="user", content="Hi")],
            catalog=["Starter", "Pro Plan X"],
        )
    )
    assert cs.product_recommendations == ["Pro Plan X"]

    tr = await toolkit.translation.translate(
        TranslationRequest(
            text="SLA",
            target_language="French",
            domain="cloud",
            glossary={"SLA": "Contrat de niveau de service"},
        )
    )
    assert tr.translated_text == "Contrat de niveau de service"
