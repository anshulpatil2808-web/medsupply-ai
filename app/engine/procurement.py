"""Pure external procurement sizing, fallback check, and PO consolidation engine."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import date, timedelta
import io
import math
from typing import TYPE_CHECKING

from app.engine.expiry import simulate_fefo_batches
from app.engine.forecast import forecast_demand, predict_stockout
from app.engine.redistribution import forecast_sum_over_days
from app.models import (
    ConsolidatedFacilityLine,
    ConsolidatedPurchaseOrder,
    CriticalityLevel,
    DemandForecast,
    Facility,
    Medicine,
    ProcurementPriority,
    ProcurementRecommendation,
    ProcurementResponse,
    StockoutPrediction,
)

if TYPE_CHECKING:
    from app.data.store import SupplyStore

SERVICE_LEVEL_Z: dict[CriticalityLevel, float] = {"A": 2.05, "B": 1.65, "C": 1.28}
DEFAULT_REVIEW_PERIOD_DAYS = 14
_PRIORITY_RANK: dict[ProcurementPriority, int] = {"CRITICAL": 0, "HIGH": 1, "NORMAL": 2}


def get_supplier_for_medicine(medicine: Medicine) -> str:
    """Return deterministic supplier name for a medicine SKU."""
    if medicine.cold_chain:
        return "ColdChain BioLogistics"
    if medicine.id in ("MED-CEFT", "MED-AZIT", "MED-SALB"):
        return "Apex Sterile Supplies"
    if medicine.id in ("MED-ORS", "MED-ARTL", "MED-IFA"):
        return "HealthBridge Generics"
    return "MedCore Pharma Distributors"


def compute_order_quantity(
    current_stock: int,
    avg_daily_demand: float,
    lead_time_days: int,
    target_cover_days: int = 21,
    pack_size: int = 10,
) -> int:
    """Compute pack-rounded procurement order quantity to restore target cover."""
    effective_days = max(target_cover_days, max(1, lead_time_days) * 3)
    deficit = max(0.0, max(0.0, avg_daily_demand) * effective_days - max(0, current_stock))
    return int(math.ceil(deficit / max(1, pack_size)) * max(1, pack_size)) if deficit > 0 else 0


def compute_procurement_metrics(
    *,
    avg_daily_demand: float,
    demand_std: float,
    lead_time_days: int,
    criticality: CriticalityLevel,
    stock_on_hand: int,
    in_transit_qty: int,
    approved_transfers_qty: int,
    expiring_unconsumed_qty: int,
    pack_size: int,
    review_period_days: int = DEFAULT_REVIEW_PERIOD_DAYS,
) -> tuple[float, float, float, int]:
    """Compute `(safety_stock, reorder_point, target_stock, order_qty)` for one SKU."""
    z = SERVICE_LEVEL_Z[criticality]
    l_days = max(1, lead_time_days)
    avg, sigma = max(0.0, avg_daily_demand), max(0.0, demand_std)

    safety_stock = round(z * sigma * math.sqrt(l_days), 2)
    reorder_point = round(avg * l_days + safety_stock, 2)
    target_stock = round(avg * (l_days + review_period_days) + safety_stock, 2)

    raw_shortfall = max(0.0, target_stock - stock_on_hand - in_transit_qty - approved_transfers_qty)
    net_order_raw = max(0.0, raw_shortfall - max(0, expiring_unconsumed_qty))
    if net_order_raw <= 1e-9:
        return safety_stock, reorder_point, target_stock, 0
    pkg = max(1, pack_size)
    return safety_stock, reorder_point, target_stock, int(math.ceil(net_order_raw / pkg) * pkg)


def _determine_priority(
    *,
    stockout_status: str,
    order_by_date: date,
    reference_date: date,
    criticality: CriticalityLevel,
) -> ProcurementPriority:
    """Assign procurement urgency priority."""
    if stockout_status == "CRITICAL" or order_by_date <= reference_date:
        return "CRITICAL"
    return "HIGH" if (stockout_status == "WARNING" or criticality == "A") else "NORMAL"


def _compute_order_by_date(
    stockout: StockoutPrediction,
    effective_position: int,
    avg_daily_forecast: float,
    lead_time_days: int,
    ref_date: date,
) -> date:
    """Compute latest PO placement date to avoid hitting safety-stock breach."""
    if stockout.stockout_date is not None:
        return stockout.stockout_date - timedelta(days=lead_time_days)
    cover_days = int(math.floor(effective_position / avg_daily_forecast)) if avg_daily_forecast > 0.0 else 30
    return ref_date + timedelta(days=cover_days - lead_time_days)


def _compute_pair_procurement_inputs(
    store: SupplyStore,
    fac: Facility,
    med: Medicine,
) -> tuple[int, int, int, DemandForecast, StockoutPrediction, int]:
    """Load stock position, forecast, stockout projection, and FEFO expiry loss for one pair."""
    hist = store.get_consumption(facility_id=fac.id, medicine_id=med.id)
    lots = store.get_inventory(facility_id=fac.id, medicine_id=med.id)
    all_orders = store.get_in_transit_orders(facility_id=fac.id, medicine_id=med.id)

    supplier_in_transit = sum(o.qty for o in all_orders if not o.po_id.startswith("XFER-"))
    approved_transfers = sum(o.qty for o in all_orders if o.po_id.startswith("XFER-"))
    stock_on_hand = sum(b.qty for b in lots)
    fc = store.get_forecast(fac.id, med.id) or forecast_demand(hist, horizon_days=30)
    so = predict_stockout(
        stock_on_hand=stock_on_hand, in_transit=all_orders, forecast=fc,
        lead_time_days=med.lead_time_days, facility_id=fac.id, facility_name=fac.name,
        medicine_id=med.id, medicine_name=med.name,
    )
    expiring_unconsumed = sum(w for _, w in simulate_fefo_batches(lots, fc).values())
    return stock_on_hand, supplier_in_transit, approved_transfers, fc, so, expiring_unconsumed


def _evaluate_pair_procurement(
    *,
    store: SupplyStore,
    fac: Facility,
    med: Medicine,
    pending_redist: int,
    review_period_days: int,
    rec_seq: int,
) -> ProcurementRecommendation | None:
    """Compute a fallback procurement recommendation for one facility-medicine pair."""
    stock_on_hand, supplier_in_transit, approved_transfers, fc, so, expiring_unconsumed = (
        _compute_pair_procurement_inputs(store, fac, med)
    )
    safety_stock, reorder_point, target_stock, base_order_qty = compute_procurement_metrics(
        avg_daily_demand=fc.avg_daily_forecast, demand_std=fc.residual_std,
        lead_time_days=med.lead_time_days, criticality=med.criticality,
        stock_on_hand=stock_on_hand, in_transit_qty=supplier_in_transit,
        approved_transfers_qty=approved_transfers, expiring_unconsumed_qty=expiring_unconsumed,
        pack_size=med.pack_size, review_period_days=review_period_days,
    )
    need_units = max(0, int(math.ceil(forecast_sum_over_days(fc, med.lead_time_days + 7) + safety_stock - stock_on_hand - supplier_in_transit - approved_transfers)))
    effective_position = stock_on_hand + supplier_in_transit + approved_transfers + pending_redist - expiring_unconsumed
    residual_qty = max(0, base_order_qty - pending_redist)
    if (need_units > 0 and pending_redist >= need_units) or (effective_position > reorder_point and so.status == "OK") or residual_qty <= 0:
        return None

    order_qty = int(math.ceil(residual_qty / med.pack_size) * med.pack_size)
    ref_date = store.dataset.reference_date
    order_by_date = _compute_order_by_date(so, effective_position, fc.avg_daily_forecast, med.lead_time_days, ref_date)
    return ProcurementRecommendation(
        id=f"PROC-{rec_seq:03d}", facility_id=fac.id, facility_name=fac.name, medicine_id=med.id, medicine_name=med.name,
        supplier_name=get_supplier_for_medicine(med), unit=med.unit, pack_size=med.pack_size,
        avg_daily_demand=fc.avg_daily_forecast, demand_std=fc.residual_std, service_level_z=SERVICE_LEVEL_Z[med.criticality],
        safety_stock=safety_stock, reorder_point=reorder_point, target_stock=target_stock,
        stock_on_hand=stock_on_hand, in_transit_qty=supplier_in_transit, approved_transfers_qty=approved_transfers,
        pending_redistribution_qty=pending_redist, expiring_unconsumed_qty=expiring_unconsumed,
        order_qty=order_qty, estimated_cost=round(order_qty * med.unit_cost, 2), order_by_date=order_by_date,
        priority=_determine_priority(stockout_status=so.status, order_by_date=order_by_date, reference_date=ref_date, criticality=med.criticality),
    )


def _consolidate_purchase_orders(
    recommendations: list[ProcurementRecommendation],
    medicines: dict[str, Medicine],
) -> list[ConsolidatedPurchaseOrder]:
    """Group facility procurement lines by `(supplier_name, medicine_id)`."""
    grouped: dict[tuple[str, str], list[ProcurementRecommendation]] = defaultdict(list)
    for rec in recommendations:
        grouped[(rec.supplier_name, rec.medicine_id)].append(rec)

    consolidated: list[ConsolidatedPurchaseOrder] = []
    for idx, ((supplier, mid), items) in enumerate(sorted(grouped.items(), key=lambda kv: kv[0]), start=1):
        med = medicines[mid]
        lines = [
            ConsolidatedFacilityLine(
                facility_id=item.facility_id, facility_name=item.facility_name,
                order_qty=item.order_qty, estimated_cost=item.estimated_cost,
                order_by_date=item.order_by_date, priority=item.priority,
            )
            for item in items
        ]
        consolidated.append(
            ConsolidatedPurchaseOrder(
                po_reference=f"CONSOL-PO-{idx:03d}", supplier_name=supplier, medicine_id=mid,
                medicine_name=med.name, unit=med.unit, pack_size=med.pack_size,
                unit_cost=med.unit_cost, total_order_qty=sum(i.order_qty for i in items),
                total_estimated_cost=round(sum(i.estimated_cost for i in items), 2),
                earliest_order_by_date=min(i.order_by_date for i in items),
                highest_priority=min(items, key=lambda i: _PRIORITY_RANK[i.priority]).priority,
                facility_lines=lines,
            )
        )
    return consolidated


def evaluate_procurement_recommendations(
    store: SupplyStore,
    review_period_days: int = DEFAULT_REVIEW_PERIOD_DAYS,
) -> ProcurementResponse:
    """Generate fallback procurement recommendations after redistribution and consolidate POs."""
    if review_period_days == DEFAULT_REVIEW_PERIOD_DAYS and store._procurement_cache is not None:
        return store._procurement_cache

    medicines = {m.id: m for m in store.list_medicines()}
    pending_by_pair: dict[tuple[str, str], int] = defaultdict(int)
    for prop in store.list_proposals(status="PENDING_APPROVAL"):
        pending_by_pair[(prop.to_facility_id, prop.medicine_id)] += prop.qty

    recommendations: list[ProcurementRecommendation] = []
    for fac in store.list_facilities():
        for med in medicines.values():
            rec = _evaluate_pair_procurement(
                store=store, fac=fac, med=med,
                pending_redist=pending_by_pair.get((fac.id, med.id), 0),
                review_period_days=review_period_days, rec_seq=len(recommendations) + 1,
            )
            if rec is not None:
                recommendations.append(rec)

    recommendations.sort(key=lambda r: (_PRIORITY_RANK[r.priority], r.order_by_date, -r.estimated_cost))
    consolidated = _consolidate_purchase_orders(recommendations, medicines)
    result = ProcurementResponse(
        total_recommendations=len(recommendations),
        total_estimated_cost=round(sum(r.estimated_cost for r in recommendations), 2),
        recommendations=recommendations,
        consolidated_purchase_orders=consolidated,
    )
    if review_period_days == DEFAULT_REVIEW_PERIOD_DAYS:
        store._procurement_cache = result
    return result


def render_purchase_orders_csv(procurement: ProcurementResponse) -> str:
    """Render consolidated supplier purchase orders as a CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "po_reference", "supplier_name", "medicine_id", "medicine_name",
            "facility_id", "facility_name", "order_qty", "unit", "pack_size",
            "unit_cost_inr", "estimated_cost_inr", "order_by_date", "priority",
        ]
    )
    for po in procurement.consolidated_purchase_orders:
        for line in po.facility_lines:
            writer.writerow(
                [
                    po.po_reference, po.supplier_name, po.medicine_id, po.medicine_name,
                    line.facility_id, line.facility_name, line.order_qty, po.unit,
                    po.pack_size, f"{po.unit_cost:.2f}", f"{line.estimated_cost:.2f}",
                    line.order_by_date.isoformat(), line.priority,
                ]
            )
    return buf.getvalue()
