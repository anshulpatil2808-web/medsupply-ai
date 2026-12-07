"""MedSupply AI FastAPI application entrypoint and route registration."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re
from typing import Annotated, AsyncIterator, Callable

from fastapi import APIRouter, FastAPI, HTTPException, Path as ApiPath, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import RequestResponseEndpoint

from app.ai.explainer import (
    DEFAULT_BRIEFING_TIMEOUT_SECONDS,
    AIStatusTracker,
    ExplanationCache,
    ask_supply_question,
    explain_facility_medicine,
    generate_daily_briefing,
)
from app.config import Settings, load_settings
from app.data.store import (
    ProposalAlreadyReviewedError,
    ProposalNotFoundError,
    SupplyStore,
    initialize_store,
)
from app.engine.expiry import evaluate_expiry_risks
from app.engine.forecast import (
    evaluate_all_stockouts,
    evaluate_facility_medicine,
    simulate_what_if,
)
from app.engine.procurement import evaluate_procurement_recommendations, render_purchase_orders_csv
from app.engine.risk import evaluate_risk_overview
from app.models import (
    AIExplainResponse,
    AIStatusResponse,
    AskRequest,
    AuditLogEntry,
    DailyBriefingResponse,
    DailyConsumption,
    ExpiryRisksResponse,
    Facility,
    FacilityMedicinePrediction,
    HealthResponse,
    InventoryResponse,
    Medicine,
    ProcurementResponse,
    ProposalDecisionRequest,
    ProposalStatus,
    RedistributionProposal,
    RiskOverviewResponse,
    StockoutPrediction,
    WhatIfRequest,
    WhatIfResponse,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"
logger = logging.getLogger(__name__)

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' https://cdn.jsdelivr.net; "
    "style-src 'self' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://*.tile.openstreetmap.org https://cdn.jsdelivr.net; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)
DOCS_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.jsdelivr.net; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_optional_id(value: str | None) -> str | None:
    """Normalize blank ID query params to None and enforce safe identifier syntax."""
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if not _ID_PATTERN.fullmatch(cleaned):
        raise ValueError("Identifier must be 1-64 alphanumeric, underscore, or hyphen chars.")
    return cleaned


def _validate_optional_days(value: str | int | None) -> int | None:
    """Normalize blank days query param to None and enforce range 1..365."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            parsed = int(value.strip())
        except ValueError as exc:
            raise ValueError("days must be an integer between 1 and 365.") from exc
    else:
        parsed = value
    if parsed < 1 or parsed > 365:
        raise ValueError("days must be between 1 and 365.")
    return parsed


OptionalIdQuery = Annotated[str | None, Query(max_length=64), AfterValidator(_validate_optional_id)]
OptionalDaysQuery = Annotated[str | int | None, Query(), AfterValidator(_validate_optional_days)]
PathId = Annotated[str, ApiPath(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


def _validate_filter_ids(store: SupplyStore, facility_id: str | None, medicine_id: str | None) -> None:
    """Raise HTTP 404 if a provided facility_id or medicine_id does not exist."""
    if facility_id is not None and store.get_facility(facility_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown facility_id '{facility_id}'.")
    if medicine_id is not None and store.get_medicine(medicine_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown medicine_id '{medicine_id}'.")


def _review_proposal_endpoint(
    store: SupplyStore,
    proposal_id: str,
    decision: ProposalDecisionRequest,
    *,
    approve: bool,
) -> RedistributionProposal:
    """Execute a proposal approval or rejection with standardized HTTP status mapping."""
    action_fn = store.approve_proposal if approve else store.reject_proposal
    try:
        return action_fn(proposal_id, decision)
    except ProposalNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProposalAlreadyReviewedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _register_data_routes(router: APIRouter) -> None:
    """Register health, reference master-data, inventory, and consumption endpoints."""
    @router.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        """Return service health status."""
        return HealthResponse(status="ok")

    @router.get("/facilities", response_model=list[Facility], tags=["data"])
    def list_facilities(request: Request) -> list[Facility]:
        """Return all simulated healthcare facilities."""
        return request.app.state.store.list_facilities()

    @router.get("/medicines", response_model=list[Medicine], tags=["data"])
    def list_medicines(request: Request) -> list[Medicine]:
        """Return all tracked essential medicines."""
        return request.app.state.store.list_medicines()

    @router.get("/inventory", response_model=InventoryResponse, tags=["data"])
    def get_inventory(request: Request, facility_id: OptionalIdQuery = None, medicine_id: OptionalIdQuery = None) -> InventoryResponse:
        """Return batch inventory and in-transit purchase orders with optional filters."""
        store: SupplyStore = request.app.state.store
        _validate_filter_ids(store, facility_id, medicine_id)
        batches = store.get_inventory(facility_id=facility_id, medicine_id=medicine_id)
        orders = store.get_in_transit_orders(facility_id=facility_id, medicine_id=medicine_id)
        return InventoryResponse(batches=batches, in_transit_orders=orders, total_on_hand=sum(b.qty for b in batches), total_in_transit=sum(o.qty for o in orders))

    @router.get("/consumption", response_model=list[DailyConsumption], tags=["data"])
    def get_consumption(request: Request, facility_id: OptionalIdQuery = None, medicine_id: OptionalIdQuery = None, days: OptionalDaysQuery = None) -> list[DailyConsumption]:
        """Return daily consumption records filtered by facility, medicine, and trailing days."""
        store: SupplyStore = request.app.state.store
        _validate_filter_ids(store, facility_id, medicine_id)
        return store.get_consumption(facility_id=facility_id, medicine_id=medicine_id, days=days)


def _register_analytics_routes(router: APIRouter) -> None:
    """Register stockout, FEFO expiry, procurement, and composite risk analytics endpoints."""
    @router.get("/predictions/stockouts", response_model=list[StockoutPrediction], tags=["predictions"])
    def get_stockout_predictions(request: Request) -> list[StockoutPrediction]:
        """Return stockout predictions for all facility-medicine pairs sorted by urgency."""
        return evaluate_all_stockouts(request.app.state.store)

    @router.get("/predictions/{facility_id}/{medicine_id}", response_model=FacilityMedicinePrediction, tags=["predictions"])
    def get_facility_medicine_prediction(request: Request, facility_id: PathId, medicine_id: PathId) -> FacilityMedicinePrediction:
        """Return history, demand forecast with 80% interval, stockout, and anomalies."""
        store: SupplyStore = request.app.state.store
        _validate_filter_ids(store, facility_id, medicine_id)
        return evaluate_facility_medicine(store, facility_id=facility_id, medicine_id=medicine_id)

    @router.get("/expiry/risks", response_model=ExpiryRisksResponse, tags=["expiry"])
    def get_expiry_risks(request: Request) -> ExpiryRisksResponse:
        """Return FEFO batch expiry risks sorted by waste value and avoidable waste summary."""
        return evaluate_expiry_risks(request.app.state.store)

    @router.get("/procurement/recommendations", response_model=ProcurementResponse, tags=["procurement"])
    def get_procurement_recommendations(request: Request) -> ProcurementResponse:
        """Return fallback procurement recommendations and consolidated supplier POs."""
        return evaluate_procurement_recommendations(request.app.state.store)

    @router.get("/procurement/purchase-order.csv", tags=["procurement"])
    def download_purchase_orders_csv(request: Request) -> PlainTextResponse:
        """Export consolidated supplier purchase orders as a CSV file."""
        csv_body = render_purchase_orders_csv(evaluate_procurement_recommendations(request.app.state.store))
        return PlainTextResponse(content=csv_body, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="purchase-order.csv"'})

    @router.get("/risk/overview", response_model=RiskOverviewResponse, tags=["risk"])
    def get_risk_overview(request: Request) -> RiskOverviewResponse:
        """Return composite 0-100 risk scores and top drivers across all pairs."""
        return evaluate_risk_overview(request.app.state.store)


def _register_workflow_routes(router: APIRouter, limiter: Limiter) -> None:
    """Register redistribution approval workflow, audit log, and what-if simulation endpoints."""
    @router.get("/redistribution/proposals", response_model=list[RedistributionProposal], tags=["redistribution"])
    def list_redistribution_proposals(request: Request, status: ProposalStatus | None = None) -> list[RedistributionProposal]:
        """Return inter-facility redistribution proposals optionally filtered by status."""
        return request.app.state.store.list_proposals(status=status)

    @router.post("/redistribution/proposals/{proposal_id}/approve", response_model=RedistributionProposal, tags=["redistribution"])
    @limiter.limit("30/minute")
    def approve_redistribution_proposal(request: Request, proposal_id: PathId, decision: ProposalDecisionRequest) -> RedistributionProposal:
        """Approve a redistribution proposal, update projected stock, and log audit entry."""
        return _review_proposal_endpoint(request.app.state.store, proposal_id, decision, approve=True)

    @router.post("/redistribution/proposals/{proposal_id}/reject", response_model=RedistributionProposal, tags=["redistribution"])
    @limiter.limit("30/minute")
    def reject_redistribution_proposal(request: Request, proposal_id: PathId, decision: ProposalDecisionRequest) -> RedistributionProposal:
        """Reject a redistribution proposal and record the decision in the audit log."""
        return _review_proposal_endpoint(request.app.state.store, proposal_id, decision, approve=False)

    @router.get("/redistribution/audit-log", response_model=list[AuditLogEntry], tags=["redistribution"])
    def get_redistribution_audit_log(request: Request) -> list[AuditLogEntry]:
        """Return the in-memory audit log of redistribution proposal approvals/rejections."""
        return request.app.state.store.get_audit_log()

    @router.post("/simulate/what-if", response_model=WhatIfResponse, tags=["simulation"])
    @limiter.limit("30/minute")
    def post_what_if_simulation(request: Request, payload: WhatIfRequest) -> WhatIfResponse:
        """Recompute stockout, transfers, and procurement under a what-if scenario."""
        store: SupplyStore = request.app.state.store
        _validate_filter_ids(store, payload.facility_id, payload.medicine_id)
        return simulate_what_if(store, payload)


def _register_ai_routes(router: APIRouter, limiter: Limiter) -> None:
    """Register Gemini AI status, pair explanation, Q&A, and daily briefing endpoints."""
    @router.get("/ai/status", response_model=AIStatusResponse, tags=["ai"])
    def get_ai_status(request: Request) -> AIStatusResponse:
        """Return Gemini configuration state, active model, last source, and fallback reason."""
        return request.app.state.ai_status.snapshot()

    @router.get("/ai/explain/{facility_id}/{medicine_id}", response_model=AIExplainResponse, tags=["ai"])
    @limiter.limit("10/minute")
    def get_ai_explain(request: Request, facility_id: PathId, medicine_id: PathId) -> AIExplainResponse:
        """Explain supply risks and actions for a facility-medicine pair (rate-limited)."""
        _validate_filter_ids(request.app.state.store, facility_id, medicine_id)
        cfg: Settings = request.app.state.settings
        return explain_facility_medicine(
            store=request.app.state.store, facility_id=facility_id, medicine_id=medicine_id,
            gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model,
            cache=request.app.state.ai_cache, status_tracker=request.app.state.ai_status,
        )

    @router.post("/ai/ask", response_model=AIExplainResponse, tags=["ai"])
    @limiter.limit("10/minute")
    def post_ai_ask(request: Request, payload: AskRequest) -> AIExplainResponse:
        """Answer a supply-chain question using top-20 risks context (rate-limited)."""
        cfg: Settings = request.app.state.settings
        return ask_supply_question(
            store=request.app.state.store, question=payload.question, gemini_api_key=cfg.gemini_api_key,
            gemini_model=cfg.gemini_model, cache=request.app.state.ai_cache, status_tracker=request.app.state.ai_status,
        )

    @router.get("/ai/briefing", response_model=DailyBriefingResponse, tags=["ai"])
    @limiter.limit("10/minute")
    def get_ai_briefing(request: Request) -> DailyBriefingResponse:
        """Generate a 5-bullet daily pharmacist briefing grounded in the risk overview."""
        cfg: Settings = request.app.state.settings
        return generate_daily_briefing(
            store=request.app.state.store, gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model,
            cache=request.app.state.ai_cache, timeout_seconds=DEFAULT_BRIEFING_TIMEOUT_SECONDS, status_tracker=request.app.state.ai_status,
        )


def _build_api_router(limiter: Limiter) -> APIRouter:
    """Build API router containing data, analytics, workflow, and AI routes."""
    router = APIRouter(prefix="/api")
    _register_data_routes(router)
    _register_analytics_routes(router)
    _register_workflow_routes(router, limiter)
    _register_ai_routes(router, limiter)
    return router


def _make_lifespan(settings: Settings) -> Callable[[FastAPI], AsyncIterator[None]]:
    """Create the FastAPI lifespan context manager that prewarms store and AI caches."""
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize deterministic synthetic data and pre-warm engine caches at startup."""
        application.state.settings = settings
        store = initialize_store(seed=settings.simulation_seed)
        evaluate_all_stockouts(store)
        evaluate_expiry_risks(store)
        evaluate_procurement_recommendations(store)
        evaluate_risk_overview(store)
        application.state.store = store
        application.state.ai_cache = ExplanationCache()
        application.state.ai_status = AIStatusTracker(
            gemini_configured=bool(settings.gemini_api_key),
            model=settings.gemini_model,
        )
        logger.info("Startup AI status: gemini_configured=%s model=%s env=%s", bool(settings.gemini_api_key), settings.gemini_model, settings.env)
        yield

    return lifespan  # type: ignore[return-value]


def _register_middleware_and_handlers(application: FastAPI, settings: Settings, limiter: Limiter) -> None:
    """Attach rate-limit handler, safe 500 error handler, compression, CORS, and security headers."""
    application.state.limiter = limiter
    application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @application.exception_handler(Exception)
    async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        """Return safe JSON 500 without leaking stack traces or sensitive context."""
        logger.error("Unhandled server error (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    application.add_middleware(GZipMiddleware, minimum_size=500)
    application.add_middleware(
        CORSMiddleware, allow_origins=list(settings.allowed_origins),
        allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
    )

    @application.middleware("http")
    async def security_headers_middleware(request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Apply defensive HTTP security and cache headers to all responses."""
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
        response.headers["Content-Security-Policy"] = DOCS_CSP_POLICY if request.url.path in ("/docs", "/redoc") else CSP_POLICY
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the MedSupply AI FastAPI application."""
    settings = custom_settings or load_settings()
    limiter = Limiter(key_func=get_remote_address)
    is_prod = settings.env.strip().lower() == "production"
    application = FastAPI(
        title="MedSupply AI",
        description="Medicine supply intelligence platform (simulated data only).",
        version="1.0.0",
        lifespan=_make_lifespan(settings),
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )
    _register_middleware_and_handlers(application, settings, limiter)
    application.include_router(_build_api_router(limiter))

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @application.get("/favicon.ico", include_in_schema=False)
        def serve_favicon() -> Response:
            """Return empty 204 so browser favicon probes never log 404s."""
            return Response(status_code=204)

        @application.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            """Serve the frontend entry page."""
            return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()
