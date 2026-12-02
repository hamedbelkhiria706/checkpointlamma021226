from functools import lru_cache
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from .config import LLMConfig
from .providers import LLMProvider, ProviderError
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
from .services import BusinessLLMToolkit


@lru_cache(maxsize=1)
def _default_toolkit() -> BusinessLLMToolkit:
    return BusinessLLMToolkit()


def get_toolkit(request: Request) -> BusinessLLMToolkit:
    toolkit = getattr(request.app.state, "llm_toolkit", None)
    return toolkit if toolkit is not None else _default_toolkit()


router = APIRouter(prefix="/api/v1")


@router.get("/health")
async def health(toolkit: BusinessLLMToolkit = Depends(get_toolkit)) -> dict[str, str]:
    return {
        "status": "ok",
        "provider": toolkit.provider.config.provider,
        "model": toolkit.provider.config.resolved_model(),
    }


@router.post("/content/generate", response_model=ContentGenerateResponse)
async def generate_content(
    payload: ContentGenerateRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> ContentGenerateResponse:
    return await toolkit.content.generate(payload)


@router.post("/content/edit", response_model=ContentEditResponse)
async def edit_content(
    payload: ContentEditRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> ContentEditResponse:
    return await toolkit.content.edit(payload)


@router.post("/content/ideate", response_model=ContentIdeateResponse)
async def ideate_content(
    payload: ContentIdeateRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> ContentIdeateResponse:
    return await toolkit.content.ideate(payload)


@router.post("/content/summarize", response_model=ContentSummarizeResponse)
async def summarize_content(
    payload: ContentSummarizeRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> ContentSummarizeResponse:
    return await toolkit.content.summarize(payload)


@router.post("/seo/keywords", response_model=SEOKeywordsResponse)
async def suggest_keywords(
    payload: SEOKeywordsRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> SEOKeywordsResponse:
    return await toolkit.seo.suggest_keywords(payload)


@router.post("/seo/metadata", response_model=SEOMetadataResponse)
async def optimize_metadata(
    payload: SEOMetadataRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> SEOMetadataResponse:
    return await toolkit.seo.optimize_metadata(payload)


@router.post("/seo/audit", response_model=SEOAuditResponse)
async def audit_seo(
    payload: SEOAuditRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> SEOAuditResponse:
    return await toolkit.seo.audit(payload)


@router.post("/moderation/check", response_model=ModerationResponse)
async def moderate_content(
    payload: ModerationRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> ModerationResponse:
    return await toolkit.moderation.moderate(payload)


@router.post("/sentiment/analyze", response_model=SentimentResponse)
async def analyze_sentiment(
    payload: SentimentRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> SentimentResponse:
    return await toolkit.sentiment.analyze(payload)


@router.post("/sentiment/batch", response_model=SentimentBatchResponse)
async def analyze_sentiment_batch(
    payload: SentimentBatchRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> SentimentBatchResponse:
    return await toolkit.sentiment.analyze_batch(payload)


@router.post("/customer-service/respond", response_model=CustomerServiceResponse)
async def customer_service_respond(
    payload: CustomerServiceRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> CustomerServiceResponse:
    return await toolkit.customer_service.respond(payload)


@router.post("/translation/translate", response_model=TranslationResponse)
async def translate_text(
    payload: TranslationRequest,
    toolkit: BusinessLLMToolkit = Depends(get_toolkit),
) -> TranslationResponse:
    return await toolkit.translation.translate(payload)


def create_app(
    config: LLMConfig | None = None,
    provider: LLMProvider | None = None,
) -> FastAPI:
    application = FastAPI(title="Business LLM Suite", version="0.1.0")
    if config is not None or provider is not None:
        application.state.llm_toolkit = BusinessLLMToolkit(
            config=config, provider=provider
        )

    @application.exception_handler(ProviderError)
    async def handle_provider_error(_request: Request, exc: ProviderError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @application.exception_handler(ValidationError)
    async def handle_validation_error(_request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": exc.errors()})

    application.include_router(router)
    return application


app = create_app()
