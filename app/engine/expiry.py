"""Pure FEFO (First-Expired, First-Out) batch expiry simulation and mitigation engine."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Sequence

from app.engine.forecast import forecast_demand
from app.models import (
    DemandForecast,
    ExpiryAction,
    ExpiryBatchRisk,
    ExpiryRiskLevel,
    ExpiryRisksResponse,
    ExpiryRisksSummary,
    Facility,
    InventoryBatch,
    Medicine,
    RedistributionProposal,
)

if TYPE_CHECKING:
    from app.data.store import SupplyStore


def classify_expiry_risk(days_to_expiry: int, projected_waste_units: int) -> ExpiryRiskLevel:
    """Classify batch expiry risk: HIGH (waste>0 & <=30d), MEDIUM (waste>0), LOW (none)."""
    if projected_waste_units <= 0:
        return "LOW"
    return "HIGH" if days_to_expiry <= 30 else "MEDIUM"


def simulate_fefo_batches(
    batches: Sequence[InventoryBatch],
    forecast: DemandForecast,
) -> dict[str, tuple[int, int]]:
    """Simulate day-by-day FEFO consumption across batches for one facility-medicine."""
    active = sorted([b for b in batches if b.qty > 0], key=lambda b: (b.days_to_expiry, b.batch_id))
    if not active:
        return {}

    remaining: dict[str, float] = {b.batch_id: float(b.qty) for b in active}
    waste: dict[str, int] = {}
    for b in active:
        if b.days_to_expiry <= 0:
            waste[b.batch_id] = b.qty
            remaining[b.batch_id] = 0.0

    max_day = max((b.days_to_expiry for b in active), default=0)
    points = forecast.daily_points
    for day in range(1, max_day + 1):
        demand_left = max(0.0, points[day - 1].point_forecast if day <= len(points) else forecast.avg_daily_forecast)
        for b in active:
            if b.days_to_expiry >= day and remaining[b.batch_id] > 0.0 and demand_left > 0.0:
                used = min(remaining[b.batch_id], demand_left)
                remaining[b.batch_id] -= used
                demand_left -= used
            if b.days_to_expiry == day and remaining[b.batch_id] > 0.0:
                waste[b.batch_id] = max(0, min(b.qty, int(round(remaining[b.batch_id]))))
                remaining[b.batch_id] = 0.0

    return {b.batch_id: (max(0, b.qty - waste.get(b.batch_id, 0)), waste.get(b.batch_id, 0)) for b in active}


def recommend_expiry_action(
    *,
    qty: int,
    days_to_expiry: int,
    consumed_before_expiry: int,
    projected_waste_units: int,
    unit_cost: float,
    cold_chain: bool,
    supplier_return_allowed: bool,
    transfer_candidate: tuple[str, str, int] | None,
) -> tuple[ExpiryAction, float, str | None, str | None, str]:
    """Select the highest-priority mitigation action for an at-risk batch."""
    if projected_waste_units <= 0:
        return ("NONE", 0.0, None, None, "No expiry waste projected under normal FEFO dispensing.")

    waste_value = round(projected_waste_units * unit_cost, 2)
    if transfer_candidate is not None and transfer_candidate[2] > 0:
        target_id, target_name, absorbable = transfer_candidate
        saved = min(projected_waste_units, absorbable)
        avoided = round(saved * unit_cost, 2)
        msg = f"Redistribute {saved} excess units to {target_name}, which can consume them before expiry in {days_to_expiry}d (avoids ₹{avoided:,.2f} waste)."
        return ("TRANSFER", avoided, target_id, target_name, msg)

    if days_to_expiry >= 7 and consumed_before_expiry >= max(1, int(0.15 * qty)):
        avoided = round(waste_value * 0.5, 2)
        msg = f"Prioritise FEFO dispensing and therapeutic substitution locally over the remaining {days_to_expiry} days to recover up to ₹{avoided:,.2f}."
        return ("USE_FIRST", avoided, None, None, msg)

    if supplier_return_allowed and not cold_chain and days_to_expiry >= 10:
        avoided = round(waste_value * 0.8, 2)
        msg = f"Initiate supplier return/credit authorization for {projected_waste_units} unopened units ({days_to_expiry}d left; recovers ~₹{avoided:,.2f})."
        return ("RETURN_TO_SUPPLIER", avoided, None, None, msg)

    msg = f"Schedule compliant pharmaceutical disposal for {projected_waste_units} units expiring in {days_to_expiry}d (₹{waste_value:,.2f} unavoidable waste)."
    return ("PLAN_DISPOSAL", 0.0, None, None, msg)


def _find_best_transfer_candidate(
    *,
    store: SupplyStore,
    source_fid: str,
    medicine: Medicine,
    days_to_expiry: int,
    facilities: dict[str, Facility],
    forecasts: dict[tuple[str, str], DemandForecast],
    stock_totals: dict[tuple[str, str], int],
) -> tuple[str, str, int] | None:
    """Find the facility best able to absorb expiring stock before expiry."""
    best: tuple[str, str, int] | None = None
    for other_fid, other_fac in facilities.items():
        if other_fid == source_fid:
            continue
        if medicine.cold_chain and not (facilities[source_fid].cold_chain_capable and other_fac.cold_chain_capable):
            continue
        transit = store.get_transit_info(source_fid, other_fid)
        transit_days = transit.transit_days if transit else 1
        if medicine.cold_chain and transit_days > 1:
            continue
        usable_window = days_to_expiry - transit_days
        if usable_window <= 2:
            continue

        demand_window = forecasts[(other_fid, medicine.id)].avg_daily_forecast * usable_window
        incoming = sum(
            o.qty
            for o in store.get_in_transit_orders(facility_id=other_fid, medicine_id=medicine.id)
            if o.days_until_arrival <= usable_window
        )
        net_absorbable = int(max(0.0, demand_window - (stock_totals[(other_fid, medicine.id)] + incoming)))
        if net_absorbable > (best[2] if best else 0):
            best = (other_fid, other_fac.name, net_absorbable)
    return best


def _build_expiry_summary(risks: list[ExpiryBatchRisk]) -> ExpiryRisksSummary:
    """Aggregate batch expiry exposure and avoidable waste statistics."""
    total_waste_value = round(sum(r.waste_value for r in risks), 2)
    total_avoidable = round(sum(r.avoidable_waste_value for r in risks), 2)
    avoidance_pct = round((total_avoidable / total_waste_value) * 100.0, 1) if total_waste_value > 0.0 else 0.0
    return ExpiryRisksSummary(
        total_batches_evaluated=len(risks),
        high_risk_count=sum(1 for r in risks if r.risk_level == "HIGH"),
        medium_risk_count=sum(1 for r in risks if r.risk_level == "MEDIUM"),
        low_risk_count=sum(1 for r in risks if r.risk_level == "LOW"),
        total_projected_waste_units=sum(r.projected_waste_units for r in risks),
        total_projected_waste_value=total_waste_value,
        total_avoidable_waste_value=total_avoidable,
        avoidance_rate_pct=min(100.0, avoidance_pct),
    )


def _index_batches_and_forecasts(
    store: SupplyStore,
    facilities: dict[str, Facility],
    medicines: dict[str, Medicine],
) -> tuple[dict[tuple[str, str], list[InventoryBatch]], dict[tuple[str, str], int], dict[tuple[str, str], DemandForecast]]:
    """Index active batches, pair stock totals, and 30-day demand forecasts."""
    stock_totals: dict[tuple[str, str], int] = defaultdict(int)
    batches_by_pair: dict[tuple[str, str], list[InventoryBatch]] = defaultdict(list)
    for b in store.get_inventory():
        batches_by_pair[(b.facility_id, b.medicine_id)].append(b)
        stock_totals[(b.facility_id, b.medicine_id)] += b.qty

    forecasts: dict[tuple[str, str], DemandForecast] = {}
    for fid in facilities:
        for mid in medicines:
            cached_fc = store.get_forecast(fid, mid)
            forecasts[(fid, mid)] = (
                cached_fc
                if cached_fc is not None
                else forecast_demand(store.get_consumption(facility_id=fid, medicine_id=mid), horizon_days=30)
            )
    return batches_by_pair, stock_totals, forecasts


def _index_active_proposals_by_batch(store: SupplyStore) -> dict[str, list[RedistributionProposal]]:
    """Group pending and approved redistribution proposals by source batch ID."""
    proposals_by_batch: dict[str, list[RedistributionProposal]] = defaultdict(list)
    for prop in store.list_proposals():
        if prop.status in ("PENDING_APPROVAL", "APPROVED"):
            for bid in prop.batch_ids:
                proposals_by_batch[bid].append(prop)
    return proposals_by_batch


def _format_aligned_proposal_transfer(
    lot: InventoryBatch,
    medicine: Medicine,
    waste_units: int,
    matching: list[RedistributionProposal],
) -> tuple[ExpiryAction, float, str | None, str | None, str]:
    """Build TRANSFER mitigation action aligned with active redistribution proposals."""
    primary = matching[0]
    waste_saved = sum(p.waste_units_avoided for p in matching)
    saved_units = min(waste_units, waste_saved if waste_saved > 0 else sum(p.qty for p in matching))
    avoided = round(saved_units * medicine.unit_cost, 2)
    plan_parts = [f"{p.id}: {p.qty} units -> {p.to_facility_name}" for p in matching]
    rationale = (
        f"Aligned with redistribution proposals ({'; '.join(plan_parts)}); "
        f"saves {saved_units} expiring units before expiry in {lot.days_to_expiry}d (avoids ₹{avoided:,.2f} waste)."
    )
    return ("TRANSFER", avoided, primary.to_facility_id, primary.to_facility_name, rationale)


def _resolve_batch_mitigation(
    *,
    store: SupplyStore,
    lot: InventoryBatch,
    fid: str,
    medicine: Medicine,
    consumed: int,
    waste_units: int,
    matching: list[RedistributionProposal],
    facilities: dict[str, Facility],
    forecasts: dict[tuple[str, str], DemandForecast],
    stock_totals: dict[tuple[str, str], int],
) -> tuple[ExpiryAction, float, str | None, str | None, str]:
    """Choose proposal-aligned transfer mitigation or stand-alone expiry recommendation."""
    if waste_units > 0 and matching:
        return _format_aligned_proposal_transfer(lot, medicine, waste_units, matching)

    candidate = (
        _find_best_transfer_candidate(
            store=store, source_fid=fid, medicine=medicine, days_to_expiry=lot.days_to_expiry,
            facilities=facilities, forecasts=forecasts, stock_totals=stock_totals,
        )
        if waste_units > 0
        else None
    )
    return recommend_expiry_action(
        qty=lot.qty, days_to_expiry=lot.days_to_expiry, consumed_before_expiry=consumed,
        projected_waste_units=waste_units, unit_cost=medicine.unit_cost,
        cold_chain=medicine.cold_chain, supplier_return_allowed=not medicine.cold_chain,
        transfer_candidate=candidate,
    )


def evaluate_expiry_risks(store: SupplyStore) -> ExpiryRisksResponse:
    """Evaluate FEFO expiry risks and prioritized mitigation actions across all batches."""
    if store._expiry_cache is not None:
        return store._expiry_cache

    facilities = {f.id: f for f in store.list_facilities()}
    medicines = {m.id: m for m in store.list_medicines()}
    batches_by_pair, stock_totals, forecasts = _index_batches_and_forecasts(store, facilities, medicines)
    proposals_by_batch = _index_active_proposals_by_batch(store)

    risks: list[ExpiryBatchRisk] = []
    for (fid, mid), lot_list in batches_by_pair.items():
        facility, medicine = facilities[fid], medicines[mid]
        fefo = simulate_fefo_batches(lot_list, forecasts[(fid, mid)])
        for lot in lot_list:
            consumed, waste_units = fefo.get(lot.batch_id, (lot.qty, 0))
            action, avoided, target_id, target_name, rationale = _resolve_batch_mitigation(
                store=store, lot=lot, fid=fid, medicine=medicine, consumed=consumed,
                waste_units=waste_units, matching=proposals_by_batch.get(lot.batch_id, []),
                facilities=facilities, forecasts=forecasts, stock_totals=stock_totals,
            )
            risks.append(
                ExpiryBatchRisk(
                    batch_id=lot.batch_id, facility_id=fid, facility_name=facility.name,
                    medicine_id=mid, medicine_name=medicine.name, qty=lot.qty,
                    expiry_date=lot.expiry_date, days_to_expiry=lot.days_to_expiry,
                    projected_units_consumed_before_expiry=consumed, projected_waste_units=waste_units,
                    waste_value=round(waste_units * medicine.unit_cost, 2), avoidable_waste_value=avoided,
                    risk_level=classify_expiry_risk(lot.days_to_expiry, waste_units),
                    recommended_action=action, transfer_target_facility_id=target_id,
                    transfer_target_facility_name=target_name, action_rationale=rationale,
                )
            )

    risks.sort(key=lambda r: (-r.waste_value, r.days_to_expiry, r.batch_id))
    result = ExpiryRisksResponse(summary=_build_expiry_summary(risks), risks=risks)
    store._expiry_cache = result
    return result
