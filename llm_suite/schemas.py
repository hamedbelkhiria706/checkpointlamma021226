from typing import Literal
from pydantic import BaseModel, Field


ContentFormat = Literal["blog_post", "article", "product_description", "social_post"]
SummaryFormat = Literal["executive_summary", "bullets", "paragraph"]
ModerationAction = Literal["approve", "flag_for_review", "auto_remove"]
SeverityLevel = Literal["none", "low", "medium", "high"]
SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]
CustomerServiceMode = Literal["chatbot", "voice_assistant", "sales_assistant"]
TranslationMode = Literal["written", "realtime_spoken"]


class ContentGenerateRequest(BaseModel):
    topic: str = Field(min_length=1)
    content_format: ContentFormat = "blog_post"
    tone: str = "professional"
    target_audience: str = "general business audience"
    length: str = "medium"
    extra_instructions: str | None = None


class ContentGenerateResponse(BaseModel):
    title: str
    content: str
    content_format: ContentFormat
    key_points: list[str] = Field(default_factory=list)


class ContentEditRequest(BaseModel):
    text: str = Field(min_length=1)
    style: str = "clear and concise"
    instructions: str | None = None


class ContentEditResponse(BaseModel):
    edited_text: str
    corrections: list[str] = Field(default_factory=list)
    alternative_phrasings: list[str] = Field(default_factory=list)


class ContentIdeateRequest(BaseModel):
    topic: str = Field(min_length=1)
    target_audience: str = "general audience"
    existing_content: list[str] = Field(default_factory=list)
    trending_topics: list[str] = Field(default_factory=list)
    count: int = Field(default=3, ge=1, le=10)


class ContentIdea(BaseModel):
    title: str
    angle: str
    outline: list[str] = Field(default_factory=list)


class ContentIdeateResponse(BaseModel):
    ideas: list[ContentIdea]


class ContentSummarizeRequest(BaseModel):
    text: str = Field(min_length=1)
    format_type: SummaryFormat = "executive_summary"
    max_bullets: int = Field(default=5, ge=1, le=15)


class ContentSummarizeResponse(BaseModel):
    summary: str
    key_takeaways: list[str] = Field(default_factory=list)


class SEOKeywordsRequest(BaseModel):
    topic: str = Field(min_length=1)
    seed_keywords: list[str] = Field(default_factory=list)
    target_audience: str = "general"
    include_voice_queries: bool = True


class SEOKeywordsResponse(BaseModel):
    primary_keywords: list[str] = Field(default_factory=list)
    long_tail_keywords: list[str] = Field(default_factory=list)
    common_search_queries: list[str] = Field(default_factory=list)
    voice_search_queries: list[str] = Field(default_factory=list)
    related_terms: list[str] = Field(default_factory=list)
    trending_topics: list[str] = Field(default_factory=list)


class SEOMetadataRequest(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    target_keywords: list[str] = Field(default_factory=list)


class SEOMetadataResponse(BaseModel):
    meta_title: str
    meta_description: str
    tags: list[str] = Field(default_factory=list)
    url_slug: str
    heading_suggestions: list[str] = Field(default_factory=list)


class SEOAuditRequest(BaseModel):
    url: str = Field(min_length=1)
    content_or_html: str = Field(min_length=1)
    mobile_friendly: bool | None = None
    load_time_ms: int | None = Field(default=None, ge=0)


class SEOAuditResponse(BaseModel):
    score: int = Field(ge=0, le=100)
    crawlability_notes: list[str] = Field(default_factory=list)
    url_structure_notes: list[str] = Field(default_factory=list)
    technical_issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class ModerationRequest(BaseModel):
    text: str = Field(min_length=1)
    policy_rules: list[str] = Field(default_factory=list)
    auto_remove_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class ModerationResponse(BaseModel):
    flagged: bool
    action: ModerationAction
    severity: SeverityLevel
    categories: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human_review: bool
    explanation: str


class SentimentRequest(BaseModel):
    text: str = Field(min_length=1)
    include_nuance: bool = True


class SentimentResponse(BaseModel):
    label: SentimentLabel
    polarity_score: float = Field(ge=-1.0, le=1.0)
    intensity: SeverityLevel
    nuances: list[str] = Field(default_factory=list)
    figurative_language_detected: list[str] = Field(default_factory=list)
    explanation: str


class SentimentBatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)
    include_nuance: bool = True


class SentimentBatchResponse(BaseModel):
    results: list[SentimentResponse]
    overall_polarity: float = Field(ge=-1.0, le=1.0)
    counts: dict[str, int] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CustomerServiceRequest(BaseModel):
    message: str = Field(min_length=1)
    mode: CustomerServiceMode = "chatbot"
    history: list[ChatTurn] = Field(default_factory=list)
    knowledge_base: list[str] = Field(default_factory=list)
    catalog: list[str] = Field(default_factory=list)
    customer_context: str | None = None


class CustomerServiceResponse(BaseModel):
    reply: str
    mode: CustomerServiceMode
    troubleshooting_steps: list[str] = Field(default_factory=list)
    product_recommendations: list[str] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)
    escalate_to_human: bool = False


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1)
    target_language: str = Field(min_length=1)
    source_language: str | None = None
    domain: str | None = None
    glossary: dict[str, str] = Field(default_factory=dict)
    mode: TranslationMode = "written"


class TranslationResponse(BaseModel):
    translated_text: str
    detected_source_language: str
    target_language: str
    domain_terms_applied: dict[str, str] = Field(default_factory=dict)
    mode: TranslationMode
