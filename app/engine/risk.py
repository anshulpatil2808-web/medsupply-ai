"""Composite supply-chain risk scoring (0-100) and driver attribution."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from app.engine.expiry import evaluate_expiry_risks
from app.engine.forecast import detect_anomalies, forecast_demand, predict_stockout
from app.models import (
    CompositeRiskLevel,
    CriticalityLevel,
    Facility,
    FacilityMedicineRisk,
    Medicine,
    RiskDriver,
    RiskLevel,
    RiskOverviewResponse,
)

if TYPE_CHECKING:
    from app.data.store import SupplyStore

_CRITICALITY_SCORE: dict[CriticalityLevel, float] = {"A": 15.0, "B": 9.0, "C": 4.0}


def classify_stockout_risk(days_of_cover: float, lead_time_days: int) -> RiskLevel:
    """Classify stockout urgency relative to replenishment lead time."""
    effective_lead = max(1, lead_time_days)
    if days_of_cover <= max(2.5, effective_lead * 0.65):
        return "critical"
    if days_of_cover <= effective_lead * 1.25:
        return "high"
    return "moderate" if days_of_cover <= effective_lead * 2.25 else "low"


def _risk_level_from_score(score: float) -> CompositeRiskLevel:
    """Map composite 0-100 score to discrete risk level."""
    if score >= 70.0:
        return "CRITICAL"
    if score >= 45.0:
        return "HIGH"
    return "MEDIUM" if score >= 25.0 else "LOW"


def _score_stockout_urgency(
    days_to_stockout: int | None,
    probability_within_lead_time: float,
) -> RiskDriver:
    """Score stockout urgency component (0-40 points)."""
    if days_to_stockout is None:
        pts = round(min(15.0, probability_within_lead_time * 15.0), 1)
        detail = "No stockout projected within 30-day horizon."
    elif days_to_stockout <= 3:
        pts = 40.0
        detail = f"Imminent stockout in {days_to_stockout} days."
    elif days_to_stockout <= 7:
        pts = round(32.0 + (7 - days_to_stockout) * 2.0, 1)
        detail = f"Critical stockout window ({days_to_stockout} days remaining)."
    elif days_to_stockout <= 14:
        pts = round(18.0 + (14 - days_to_stockout) * 2.0, 1)
        detail = f"Stockout warning within 2 weeks ({days_to_stockout} days)."
    else:
        pts = round(max(4.0, (30 - days_to_stockout) * 1.0), 1)
        detail = f"Moderate runway ({days_to_stockout} days to stockout)."
    return RiskDriver(factor="stockout_urgency", contribution=pts, detail=detail)


def compute_composite_risk(
    *,
    days_to_stockout: int | None,
    probability_within_lead_time: float,
    criticality: CriticalityLevel,
    avg_daily_forecast: float,
    residual_std: float,
    anomaly_count: int,
    stock_on_hand: int,
    expiring_waste_units: int,
    has_high_expiry_risk: bool,
    lead_time_days: int,
) -> tuple[float, CompositeRiskLevel, list[RiskDriver]]:
    """Compute composite 0-100 risk score and top contributing drivers."""
    cv = residual_std / max(avg_daily_forecast, 0.5)
    vol_pts = round(min(15.0, cv * 18.0 + min(3.0, anomaly_count * 1.5)), 1)
    expiry_pts = (
        round(min(15.0, (expiring_waste_units / max(stock_on_hand, 1)) * 15.0 + (4.0 if has_high_expiry_risk else 0.0)), 1)
        if expiring_waste_units > 0
        else 0.0
    )
    drivers = [
        _score_stockout_urgency(days_to_stockout, probability_within_lead_time),
        RiskDriver(factor="criticality", contribution=_CRITICALITY_SCORE[criticality], detail=f"Essentiality class {criticality}."),
        RiskDriver(factor="demand_volatility", contribution=vol_pts, detail=f"Residual std {residual_std:.2f}/day with {anomaly_count} surge days."),
        RiskDriver(
            factor="expiry_waste",
            contribution=expiry_pts,
            detail=f"{expiring_waste_units} units projected to expire unconsumed." if expiring_waste_units > 0 else "No projected expiry waste.",
        ),
        RiskDriver(factor="supplier_lead_time", contribution=round(min(15.0, lead_time_days * 2.0), 1), detail=f"Supplier lead time is {lead_time_days} days."),
    ]
    drivers.sort(key=lambda d: -d.contribution)
    total = round(min(100.0, sum(d.contribution for d in drivers)), 1)
    return total, _risk_level_from_score(total), drivers[:3]


def _score_pair_risk(
    *,
    store: SupplyStore,
    fac: Facility,
    med: Medicine,
    waste_units: int,
    has_high_expiry: bool,
) -> FacilityMedicineRisk:
    """Evaluate composite risk score and drivers for one facility-medicine pair."""
    hist = store.get_consumption(facility_id=fac.id, medicine_id=med.id)
    batches = store.get_inventory(facility_id=fac.id, medicine_id=med.id)
    orders = store.get_in_transit_orders(facility_id=fac.id, medicine_id=med.id)
    stock = sum(b.qty for b in batches)
    fc = forecast_demand(hist, horizon_days=30)
    so = predict_stockout(
        stock_on_hand=stock, in_transit=orders, forecast=fc,
        lead_time_days=med.lead_time_days, facility_id=fac.id, facility_name=fac.name,
        medicine_id=med.id, medicine_name=med.name,
    )
    score, level, top_drivers = compute_composite_risk(
        days_to_stockout=so.days_to_stockout,
        probability_within_lead_time=so.probability_within_lead_time,
        criticality=med.criticality, avg_daily_forecast=fc.avg_daily_forecast,
        residual_std=fc.residual_std, anomaly_count=len(detect_anomalies(hist)),
        stock_on_hand=stock, expiring_waste_units=waste_units,
        has_high_expiry_risk=has_high_expiry, lead_time_days=med.lead_time_days,
    )
    return FacilityMedicineRisk(
        facility_id=fac.id, facility_name=fac.name, medicine_id=med.id, medicine_name=med.name,
        criticality=med.criticality, stock_on_hand=stock, days_to_stockout=so.days_to_stockout,
        stockout_status=so.status, expiring_waste_units=waste_units, lead_time_days=med.lead_time_days,
        risk_score=score, risk_level=level, top_drivers=top_drivers,
    )


def evaluate_risk_overview(store: SupplyStore) -> RiskOverviewResponse:
    """Compute composite 0-100 risk scores for all facility-medicine pairs."""
    if store._risk_overview_cache is not None:
        return store._risk_overview_cache

    expiry_response = evaluate_expiry_risks(store)
    waste_by_pair: dict[tuple[str, str], int] = defaultdict(int)
    high_expiry_pairs: set[tuple[str, str]] = set()
    for er in expiry_response.risks:
        waste_by_pair[(er.facility_id, er.medicine_id)] += er.projected_waste_units
        if er.risk_level == "HIGH":
            high_expiry_pairs.add((er.facility_id, er.medicine_id))

    items = [
        _score_pair_risk(
            store=store, fac=fac, med=med,
            waste_units=waste_by_pair.get((fac.id, med.id), 0),
            has_high_expiry=(fac.id, med.id) in high_expiry_pairs,
        )
        for fac in store.list_facilities()
        for med in store.list_medicines()
    ]
    items.sort(key=lambda i: (-i.risk_score, i.days_to_stockout or 9999))
    avg_score = round(sum(i.risk_score for i in items) / len(items), 1) if items else 0.0
    result = RiskOverviewResponse(
        total_evaluated=len(items),
        critical_count=sum(1 for i in items if i.risk_level == "CRITICAL"),
        high_count=sum(1 for i in items if i.risk_level == "HIGH"),
        medium_count=sum(1 for i in items if i.risk_level == "MEDIUM"),
        low_count=sum(1 for i in items if i.risk_level == "LOW"),
        average_risk_score=avg_score,
        items=items,
    )
    store._risk_overview_cache = result
    return result
