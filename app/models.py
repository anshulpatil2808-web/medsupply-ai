"""Pydantic v2 domain and API schema definitions for MedSupply AI."""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")

RiskLevel = Literal["critical", "high", "moderate", "low"]
ExpiryRiskLevel = Literal["HIGH", "MEDIUM", "LOW"]
ExpiryAction = Literal["TRANSFER", "USE_FIRST", "RETURN_TO_SUPPLIER", "PLAN_DISPOSAL", "NONE"]
ProposalStatus = Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]
ProcurementPriority = Literal["CRITICAL", "HIGH", "NORMAL"]
StockoutStatus = Literal["CRITICAL", "WARNING", "OK"]
CompositeRiskLevel = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
ConfidenceLevel = Literal["low", "medium", "high"]
AISource = Literal["gemini", "rules"]
FacilityType = Literal["district_hospital", "PHC", "CHC"]
CriticalityLevel = Literal["A", "B", "C"]
ExplainSource = Literal["gemini", "rule_based"]


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: Literal["ok"] = "ok"


class Facility(BaseModel):
    """Healthcare facility participating in the supply network."""

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    type: FacilityType
    city: str = Field(..., min_length=1, max_length=80)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    storage_capacity: int = Field(..., gt=0)
    cold_chain_capable: bool = True


class Medicine(BaseModel):
    """Essential medicine SKU tracked across facilities."""

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    unit: str = Field(..., min_length=1, max_length=40)
    pack_size: int = Field(..., ge=1)
    unit_cost: float = Field(..., gt=0)
    cold_chain: bool = False
    lead_time_days: int = Field(..., ge=1, le=60)
    criticality: CriticalityLevel


class InventoryBatch(BaseModel):
    """Individual lot/batch of a medicine held at a facility."""

    batch_id: str = Field(..., min_length=1, max_length=64)
    facility_id: str = Field(..., min_length=1, max_length=64)
    medicine_id: str = Field(..., min_length=1, max_length=64)
    qty: int = Field(..., ge=0)
    expiry_date: date
    days_to_expiry: int


class InTransitOrder(BaseModel):
    """Open supplier purchase order currently in transit to a facility."""

    po_id: str = Field(..., min_length=1, max_length=64)
    facility_id: str = Field(..., min_length=1, max_length=64)
    medicine_id: str = Field(..., min_length=1, max_length=64)
    qty: int = Field(..., gt=0)
    order_date: date
    expected_arrival_date: date
    days_until_arrival: int = Field(..., ge=1)
    supplier_name: str = Field(..., min_length=1, max_length=120)


class DailyConsumption(BaseModel):
    """Single-day recorded consumption for a facility and medicine."""

    date: date
    facility_id: str = Field(..., min_length=1, max_length=64)
    medicine_id: str = Field(..., min_length=1, max_length=64)
    qty: int = Field(..., ge=0)


class FacilityDistance(BaseModel):
    """Haversine distance and road transit estimate between two facilities."""

    from_facility_id: str
    to_facility_id: str
    distance_km: float = Field(..., ge=0.0)
    transit_hours: float = Field(..., ge=0.0)
    transit_days: int = Field(..., ge=0)


class InventoryResponse(BaseModel):
    """Filtered inventory batches and in-transit purchase orders."""

    batches: list[InventoryBatch]
    in_transit_orders: list[InTransitOrder]
    total_on_hand: int = Field(..., ge=0)
    total_in_transit: int = Field(..., ge=0)


class ExplainRequest(BaseModel):
    """Validated input for decision explanation requests."""

    question: str = Field(..., min_length=3, max_length=500)
    facility_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    medicine_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class ExplainResponse(BaseModel):
    """Structured explanation output from Gemini or deterministic fallback."""

    source: ExplainSource
    summary: str
    factors: list[str]
    recommended_steps: list[str]


class ForecastPoint(BaseModel):
    """Single day demand forecast with 80% prediction interval."""

    date: date
    point_forecast: float = Field(..., ge=0.0)
    lower_80: float = Field(..., ge=0.0)
    upper_80: float = Field(..., ge=0.0)


class DemandForecast(BaseModel):
    """Holt-Winters demand forecast result with backtest accuracy."""

    alpha: float
    beta: float
    residual_std: float = Field(..., ge=0.0)
    backtest_mape: float = Field(..., ge=0.0)
    backtest_mae: float = Field(default=0.0, ge=0.0)
    backtest_wape: float = Field(default=0.0, ge=0.0)
    avg_daily_forecast: float = Field(..., ge=0.0)
    daily_points: list[ForecastPoint]


class StockoutPrediction(BaseModel):
    """Stockout simulation summary for a facility-medicine pair."""

    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    stock_on_hand: int = Field(..., ge=0)
    in_transit_qty: int = Field(..., ge=0)
    lead_time_days: int = Field(..., ge=1)
    avg_daily_forecast: float = Field(..., ge=0.0)
    days_to_stockout: int | None
    stockout_date: date | None
    stockout_gap_days: int = Field(default=0, ge=0)
    probability_within_lead_time: float = Field(..., ge=0.0, le=1.0)
    status: StockoutStatus
    backtest_mape: float = Field(..., ge=0.0)
    backtest_mae: float = Field(default=0.0, ge=0.0)
    backtest_wape: float = Field(default=0.0, ge=0.0)


class AnomalyPoint(BaseModel):
    """Flagged consumption anomaly exceeding mean + threshold * std."""

    date: date
    qty: int = Field(..., ge=0)
    mean: float = Field(..., ge=0.0)
    std: float = Field(..., ge=0.0)
    z_score: float


class FacilityMedicinePrediction(BaseModel):
    """Detailed history, forecast, prediction interval, stockout, and anomalies."""

    facility: Facility
    medicine: Medicine
    stock_on_hand: int = Field(..., ge=0)
    in_transit_orders: list[InTransitOrder]
    history: list[DailyConsumption]
    forecast: DemandForecast
    stockout: StockoutPrediction
    anomalies: list[AnomalyPoint]


class ExpiryBatchRisk(BaseModel):
    """FEFO expiry simulation and recommended mitigation action for a batch."""

    batch_id: str
    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    qty: int = Field(..., ge=0)
    expiry_date: date
    days_to_expiry: int
    projected_units_consumed_before_expiry: int = Field(..., ge=0)
    projected_waste_units: int = Field(..., ge=0)
    waste_value: float = Field(..., ge=0.0)
    avoidable_waste_value: float = Field(..., ge=0.0)
    risk_level: ExpiryRiskLevel
    recommended_action: ExpiryAction
    transfer_target_facility_id: str | None = None
    transfer_target_facility_name: str | None = None
    action_rationale: str


class ExpiryRisksSummary(BaseModel):
    """Network-wide summary of expiry waste exposure and avoidable value."""

    total_batches_evaluated: int = Field(..., ge=0)
    high_risk_count: int = Field(..., ge=0)
    medium_risk_count: int = Field(..., ge=0)
    low_risk_count: int = Field(..., ge=0)
    total_projected_waste_units: int = Field(..., ge=0)
    total_projected_waste_value: float = Field(..., ge=0.0)
    total_avoidable_waste_value: float = Field(..., ge=0.0)
    avoidance_rate_pct: float = Field(..., ge=0.0, le=100.0)


class ExpiryRisksResponse(BaseModel):
    """Response payload for GET /api/expiry/risks."""

    summary: ExpiryRisksSummary
    risks: list[ExpiryBatchRisk]


class RedistributionProposal(BaseModel):
    """Inter-facility stock transfer proposal pending clinical/supply approval."""

    id: str
    medicine_id: str
    medicine_name: str
    from_facility_id: str
    from_facility_name: str
    to_facility_id: str
    to_facility_name: str
    qty: int = Field(..., gt=0)
    batch_ids: list[str]
    transit_days: int = Field(..., ge=1)
    distance_km: float = Field(..., ge=0.0)
    shortage_days_averted: int = Field(..., ge=0)
    waste_units_avoided: int = Field(..., ge=0)
    cost_saved: float = Field(..., ge=0.0)
    impact_score: float = Field(default=0.0, ge=0.0)
    status: ProposalStatus = "PENDING_APPROVAL"
    reviewed_by: str | None = None
    review_reason: str | None = None
    reviewed_at: datetime | None = None


class ProposalDecisionRequest(BaseModel):
    """Validated approval or rejection payload."""

    approver_name: str = Field(..., min_length=2, max_length=100)
    reason: str = Field(..., min_length=3, max_length=400)

    @field_validator("approver_name", "reason")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank-only values."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Field cannot be blank.")
        return cleaned


class AuditLogEntry(BaseModel):
    """Immutable audit log entry for redistribution approval/rejection decisions."""

    timestamp: datetime
    proposal_id: str
    action: Literal["APPROVED", "REJECTED"]
    approver_name: str
    reason: str
    details: str


class ProcurementRecommendation(BaseModel):
    """Per-facility procurement recommendation when redistribution cannot cover need."""

    id: str
    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    supplier_name: str
    unit: str
    pack_size: int = Field(..., ge=1)
    avg_daily_demand: float = Field(..., ge=0.0)
    demand_std: float = Field(..., ge=0.0)
    service_level_z: float = Field(..., gt=0.0)
    safety_stock: float = Field(..., ge=0.0)
    reorder_point: float = Field(..., ge=0.0)
    target_stock: float = Field(..., ge=0.0)
    stock_on_hand: int = Field(..., ge=0)
    in_transit_qty: int = Field(..., ge=0)
    approved_transfers_qty: int = Field(..., ge=0)
    pending_redistribution_qty: int = Field(..., ge=0)
    expiring_unconsumed_qty: int = Field(..., ge=0)
    order_qty: int = Field(..., gt=0)
    estimated_cost: float = Field(..., ge=0.0)
    order_by_date: date
    priority: ProcurementPriority


class ConsolidatedFacilityLine(BaseModel):
    """Facility allocation inside a consolidated supplier purchase order."""

    facility_id: str
    facility_name: str
    order_qty: int = Field(..., gt=0)
    estimated_cost: float = Field(..., ge=0.0)
    order_by_date: date
    priority: ProcurementPriority


class ConsolidatedPurchaseOrder(BaseModel):
    """Consolidated purchase order grouped by supplier and medicine."""

    po_reference: str
    supplier_name: str
    medicine_id: str
    medicine_name: str
    unit: str
    pack_size: int = Field(..., ge=1)
    unit_cost: float = Field(..., gt=0.0)
    total_order_qty: int = Field(..., gt=0)
    total_estimated_cost: float = Field(..., ge=0.0)
    earliest_order_by_date: date
    highest_priority: ProcurementPriority
    facility_lines: list[ConsolidatedFacilityLine]


class ProcurementResponse(BaseModel):
    """Response payload for GET /api/procurement/recommendations."""

    total_recommendations: int = Field(..., ge=0)
    total_estimated_cost: float = Field(..., ge=0.0)
    recommendations: list[ProcurementRecommendation]
    consolidated_purchase_orders: list[ConsolidatedPurchaseOrder]


class RiskDriver(BaseModel):
    """Individual factor contributing to a composite supply risk score."""

    factor: str
    contribution: float = Field(..., ge=0.0)
    detail: str


class FacilityMedicineRisk(BaseModel):
    """Composite 0-100 risk score and top drivers for one facility-medicine pair."""

    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    criticality: CriticalityLevel
    stock_on_hand: int = Field(..., ge=0)
    days_to_stockout: int | None
    stockout_status: StockoutStatus
    expiring_waste_units: int = Field(..., ge=0)
    lead_time_days: int = Field(..., ge=1)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: CompositeRiskLevel
    top_drivers: list[RiskDriver]


class RiskOverviewResponse(BaseModel):
    """Network-wide composite risk summary and ranked items."""

    total_evaluated: int = Field(..., ge=0)
    critical_count: int = Field(..., ge=0)
    high_count: int = Field(..., ge=0)
    medium_count: int = Field(..., ge=0)
    low_count: int = Field(..., ge=0)
    average_risk_score: float = Field(..., ge=0.0, le=100.0)
    items: list[FacilityMedicineRisk]


class RecommendedAction(BaseModel):
    """Actionable mitigation step returned by the AI or rule explainer."""

    action: str
    expected_impact: str
    owner: str


class StructuredExplanation(BaseModel):
    """Strict JSON schema requested from Gemini and validated via Pydantic."""

    summary: str
    why_shortage_may_occur: list[str]
    affected_facilities: list[str]
    recommended_actions: list[RecommendedAction]
    confidence: ConfidenceLevel
    caveats: str


class AIExplainResponse(StructuredExplanation):
    """Final explanation payload returned by AI endpoints."""

    source: AISource
    cached: bool = False
    fact_sheet_hash: str
    facts_used: dict[str, Any] = Field(default_factory=dict)


class DailyBriefingStructured(BaseModel):
    """Strict 5-bullet schema requested from Gemini for the district pharmacist briefing."""

    headline: str
    bullets: list[str] = Field(..., min_length=5, max_length=5)


class DailyBriefingResponse(DailyBriefingStructured):
    """Final daily AI briefing payload with source, cache metadata, and facts used."""

    reference_date: date
    source: AISource
    cached: bool = False
    fact_sheet_hash: str
    facts_used: dict[str, Any] = Field(default_factory=dict)


class AIStatusResponse(BaseModel):
    """Runtime AI provider configuration and last explanation outcome."""

    gemini_configured: bool
    model: str
    last_source: AISource
    last_fallback_reason: str | None = None


class AskRequest(BaseModel):
    """Validated natural-language question for POST /api/ai/ask."""

    question: str = Field(..., min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        """Strip control chars, normalize whitespace, and reject short/blank prompts."""
        cleaned = " ".join(_CTRL_RE.sub(" ", value).split()).strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-control characters.")
        if len(cleaned) > 500:
            raise ValueError("Question must not exceed 500 characters.")
        return cleaned


class WhatIfRequest(BaseModel):
    """Validated parameters for a demand/supplier-delay what-if simulation."""

    facility_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    medicine_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    demand_change_pct: float = Field(default=0.0, ge=-80.0, le=300.0)
    supplier_delay_days: int = Field(default=0, ge=0, le=30)


class WhatIfResponse(BaseModel):
    """Side-by-side baseline vs simulated stockout, transfer, and procurement diff."""

    facility_id: str
    facility_name: str
    medicine_id: str
    medicine_name: str
    demand_change_pct: float
    supplier_delay_days: int
    baseline_stockout: StockoutPrediction
    simulated_stockout: StockoutPrediction
    days_to_stockout_delta: int | None
    probability_delta: float
    status_changed: bool
    baseline_transfers_count: int = Field(..., ge=0)
    simulated_transfers_count: int = Field(..., ge=0)
    baseline_transfer_qty: int = Field(..., ge=0)
    simulated_transfer_qty: int = Field(..., ge=0)
    transfer_diff_summary: list[str]
    simulated_proposals: list[RedistributionProposal]
    baseline_order_qty: int = Field(..., ge=0)
    simulated_order_qty: int = Field(..., ge=0)
    order_qty_delta: int
    baseline_estimated_cost: float = Field(..., ge=0.0)
    simulated_estimated_cost: float = Field(..., ge=0.0)
    cost_delta: float
    simulated_procurement: ProcurementRecommendation | None = None
