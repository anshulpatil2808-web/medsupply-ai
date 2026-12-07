"""Greedy inter-facility stock redistribution optimizer with safety, expiry, and cold-chain constraints."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from app.engine.expiry import simulate_fefo_batches
from app.engine.forecast import forecast_demand, predict_stockout
from app.models import (
    DemandForecast,
    Facility,
    InventoryBatch,
    Medicine,
    RedistributionProposal,
    StockoutPrediction,
)

if TYPE_CHECKING:
    from app.data.store import SupplyStore

DEFAULT_MAX_VEHICLE_LOAD_UNITS = 500
_CRIT_WEIGHTS: dict[str, float] = {"A": 3.0, "B": 2.0, "C": 1.0}
_DonorCandidate = tuple[tuple[int, int, float], str, int, list[str], int, float, int]


@dataclass
class _OptimizerState:
    """Mutable working state for greedy inter-facility redistribution matching."""

    facilities: dict[str, Facility]
    medicines: dict[str, Medicine]
    batches_by_pair: dict[tuple[str, str], list[InventoryBatch]]
    forecasts: dict[tuple[str, str], DemandForecast]
    stockouts: dict[tuple[str, str], StockoutPrediction]
    fefo_waste_by_batch: dict[str, int]
    safety_map: dict[tuple[str, str], int]
    need_map: dict[tuple[str, str], int]
    surplus_map: dict[tuple[str, str], int]
    virtual_stock: dict[tuple[str, str], int]
    virtual_in_transit: dict[tuple[str, str], int]
    batch_remaining: dict[str, int]


def compute_transferable_surplus(
    current_stock: int,
    avg_daily_demand: float,
    safe_cover_days: int = 14,
) -> int:
    """Compute surplus units above a donor facility's safe coverage buffer."""
    safe_buffer = int(math.ceil(max(0.0, avg_daily_demand) * max(1, safe_cover_days)))
    return max(0, current_stock - safe_buffer)


def compute_safety_stock(
    avg_daily_demand: float,
    residual_std: float,
    lead_time_days: int,
    z_score: float = 1.65,
) -> int:
    """Compute service-level safety stock units for a facility-medicine pair."""
    if avg_daily_demand <= 0.0:
        return 0
    sigma_term = z_score * max(0.0, residual_std) * math.sqrt(max(1, lead_time_days))
    return int(math.ceil(max(sigma_term, avg_daily_demand * 2.0)))


def forecast_sum_over_days(forecast: DemandForecast, days: int) -> float:
    """Sum forecasted demand over `days`, extending beyond horizon with avg_daily_forecast."""
    if days <= 0:
        return 0.0
    points = forecast.daily_points
    total = sum(p.point_forecast for p in points[:days])
    if days > len(points):
        total += (days - len(points)) * forecast.avg_daily_forecast
    return total


def compute_need_and_surplus(
    *,
    stock_on_hand: int,
    in_transit_qty: int,
    forecast: DemandForecast,
    lead_time_days: int,
    expiring_waste_units: int,
) -> tuple[int, int, int]:
    """Compute `(safety_stock, need, sendable_surplus)` for a facility-medicine pair."""
    safety_stock = compute_safety_stock(
        avg_daily_demand=forecast.avg_daily_forecast,
        residual_std=forecast.residual_std,
        lead_time_days=lead_time_days,
    )
    need = max(
        0,
        int(math.ceil(forecast_sum_over_days(forecast, lead_time_days + 7) + safety_stock - stock_on_hand - in_transit_qty)),
    )
    safe_surplus = max(
        0,
        int(math.floor(stock_on_hand - forecast_sum_over_days(forecast, lead_time_days + 14) - safety_stock)),
    )
    sendable = min(max(0, stock_on_hand - safety_stock), max(safe_surplus, expiring_waste_units))
    return safety_stock, need, sendable


def _round_down_pack(units: int, pack_size: int) -> int:
    """Round units down to an exact multiple of pack_size."""
    return (units // pack_size) * pack_size if (units >= pack_size and pack_size > 0) else 0


def _round_up_pack(units: int, pack_size: int) -> int:
    """Round positive units up to the nearest multiple of pack_size."""
    return int(math.ceil(units / pack_size) * pack_size) if (units > 0 and pack_size > 0) else 0


def _init_pair_optimizer_state(store: SupplyStore, state: _OptimizerState, fac: Facility, med: Medicine) -> None:
    """Populate initial forecast, stockout, FEFO waste, need, and surplus for one pair."""
    key = (fac.id, med.id)
    lots = sorted(state.batches_by_pair.get(key, []), key=lambda b: (b.days_to_expiry, b.batch_id))
    orders = store.get_in_transit_orders(facility_id=fac.id, medicine_id=med.id)
    on_hand, in_transit = sum(b.qty for b in lots), sum(o.qty for o in orders)
    fc = store.get_forecast(fac.id, med.id) or forecast_demand(
        store.get_consumption(facility_id=fac.id, medicine_id=med.id), horizon_days=30,
    )
    so = predict_stockout(
        stock_on_hand=on_hand, in_transit=orders, forecast=fc, lead_time_days=med.lead_time_days,
        facility_id=fac.id, facility_name=fac.name, medicine_id=med.id, medicine_name=med.name,
    )
    fefo = simulate_fefo_batches(lots, fc)
    pair_waste = 0
    for lot in lots:
        state.batch_remaining[lot.batch_id] = lot.qty
        _, waste_u = fefo.get(lot.batch_id, (lot.qty, 0))
        state.fefo_waste_by_batch[lot.batch_id] = waste_u
        pair_waste += waste_u

    safety, need, surplus = compute_need_and_surplus(
        stock_on_hand=on_hand, in_transit_qty=in_transit, forecast=fc,
        lead_time_days=med.lead_time_days, expiring_waste_units=pair_waste,
    )
    state.forecasts[key], state.stockouts[key] = fc, so
    state.safety_map[key], state.need_map[key], state.surplus_map[key] = safety, need, surplus
    state.virtual_stock[key], state.virtual_in_transit[key] = on_hand, in_transit


def _prepare_optimizer_state(store: SupplyStore) -> _OptimizerState:
    """Build initial forecast, stockout, safety stock, need, and surplus maps."""
    facilities = {f.id: f for f in store.list_facilities()}
    medicines = {m.id: m for m in store.list_medicines()}
    batches_by_pair: dict[tuple[str, str], list[InventoryBatch]] = defaultdict(list)
    for b in store.get_inventory():
        if b.qty > 0:
            batches_by_pair[(b.facility_id, b.medicine_id)].append(b)

    state = _OptimizerState(
        facilities=facilities, medicines=medicines, batches_by_pair=batches_by_pair,
        forecasts={}, stockouts={}, fefo_waste_by_batch={}, safety_map={},
        need_map={}, surplus_map={}, virtual_stock={}, virtual_in_transit={}, batch_remaining={},
    )
    for fac in facilities.values():
        for med in medicines.values():
            _init_pair_optimizer_state(store, state, fac, med)
    return state


def _get_eligible_donor_batches(
    state: _OptimizerState,
    don_key: tuple[str, str],
    transit_days: int,
) -> list[InventoryBatch]:
    """Return donor batches sorted by near-expiry FEFO waste priority first."""
    return sorted(
        [
            b
            for b in state.batches_by_pair.get(don_key, [])
            if state.batch_remaining[b.batch_id] > 0 and b.days_to_expiry > transit_days
        ],
        key=lambda b: (0 if state.fefo_waste_by_batch.get(b.batch_id, 0) > 0 else 1, b.days_to_expiry, b.batch_id),
    )


def _allocate_from_eligible_batches(
    *,
    eligible: list[InventoryBatch],
    state: _OptimizerState,
    med: Medicine,
    max_give: int,
    transit_days: int,
    rec_cover: float,
    rec_daily: float,
) -> tuple[int, list[str], int, bool]:
    """Select pack-aligned donor batch quantities that fit within recipient expiry absorption."""
    chosen_ids: list[str] = []
    allocated = waste_avoided = 0
    uses_expiring = False
    for batch in eligible:
        if allocated >= max_give:
            break
        consumable_days = max(0.0, float(batch.days_to_expiry) - max(float(transit_days), rec_cover + (allocated / rec_daily)))
        pack_qty = _round_down_pack(
            min(state.batch_remaining[batch.batch_id], max_give - allocated, int(math.floor(rec_daily * consumable_days))),
            med.pack_size,
        )
        if pack_qty <= 0:
            continue
        chosen_ids.append(batch.batch_id)
        allocated += pack_qty
        bw = state.fefo_waste_by_batch.get(batch.batch_id, 0)
        if bw > 0:
            uses_expiring = True
            waste_avoided += min(pack_qty, bw)
    return _round_down_pack(allocated, med.pack_size), chosen_ids, waste_avoided, uses_expiring


def _evaluate_donor_for_recipient(
    *,
    store: SupplyStore,
    state: _OptimizerState,
    don_fid: str,
    rec_fid: str,
    med: Medicine,
    desired_units: int,
    route_cap: int,
) -> _DonorCandidate | None:
    """Evaluate feasibility and score for transferring from `don_fid` to `rec_fid`."""
    don_fac, rec_fac = state.facilities[don_fid], state.facilities[rec_fid]
    don_key, rec_key = (don_fid, med.id), (rec_fid, med.id)
    if state.surplus_map[don_key] < med.pack_size or route_cap < med.pack_size or state.virtual_stock[don_key] - state.safety_map[don_key] < med.pack_size:
        return None
    transit = store.get_transit_info(don_fid, rec_fid)
    if transit is None or (med.cold_chain and (not (don_fac.cold_chain_capable and rec_fac.cold_chain_capable) or transit.transit_days > 1)):
        return None

    eligible = _get_eligible_donor_batches(state, don_key, transit.transit_days)
    rec_daily = state.forecasts[rec_key].avg_daily_forecast
    if not eligible or rec_daily <= 0.0:
        return None

    max_give = min(state.surplus_map[don_key], state.virtual_stock[don_key] - state.safety_map[don_key], route_cap, desired_units)
    rec_cover = (state.virtual_stock[rec_key] + state.virtual_in_transit[rec_key]) / rec_daily
    allocated, chosen_ids, waste_avoided, uses_expiring = _allocate_from_eligible_batches(
        eligible=eligible, state=state, med=med, max_give=max_give,
        transit_days=transit.transit_days, rec_cover=rec_cover, rec_daily=rec_daily,
    )
    if allocated < med.pack_size or not chosen_ids:
        return None
    score = (0 if uses_expiring else 1, transit.transit_days, transit.distance_km)
    return (score, don_fid, allocated, chosen_ids, transit.transit_days, transit.distance_km, waste_avoided)


def _apply_virtual_allocation(
    state: _OptimizerState,
    don_fid: str,
    rec_fid: str,
    mid: str,
    qty: int,
    batch_ids: list[str],
) -> None:
    """Update virtual balances and remaining batch quantities after choosing a transfer."""
    qty_left = qty
    for bid in batch_ids:
        take = min(qty_left, state.batch_remaining[bid])
        state.batch_remaining[bid] -= take
        if state.fefo_waste_by_batch.get(bid, 0) > 0:
            state.fefo_waste_by_batch[bid] = max(0, state.fefo_waste_by_batch[bid] - take)
        qty_left -= take
    state.virtual_stock[(don_fid, mid)] -= qty
    state.surplus_map[(don_fid, mid)] = max(0, state.surplus_map[(don_fid, mid)] - qty)
    state.virtual_in_transit[(rec_fid, mid)] += qty


def _select_best_donor_candidate(
    store: SupplyStore,
    state: _OptimizerState,
    rec_fid: str,
    med: Medicine,
    desired: int,
    route_cap: dict[tuple[str, str], int],
) -> _DonorCandidate | None:
    """Pick the highest-priority feasible donor route for one recipient deficit."""
    candidates = [
        cand
        for don_fid in state.facilities
        if don_fid != rec_fid
        and (
            cand := _evaluate_donor_for_recipient(
                store=store, state=state, don_fid=don_fid, rec_fid=rec_fid,
                med=med, desired_units=desired, route_cap=route_cap[(don_fid, rec_fid)],
            )
        )
        is not None
    ]
    return min(candidates, key=lambda c: c[0]) if candidates else None


def _build_proposal_record(
    state: _OptimizerState,
    candidate: _DonorCandidate,
    rec_fid: str,
    med: Medicine,
    urgency_weight: float,
) -> RedistributionProposal:
    """Construct a RedistributionProposal record from a chosen donor allocation."""
    _, don_fid, qty, batch_ids, transit_days, dist_km, waste_avoided = candidate
    rec_daily = state.forecasts[(rec_fid, med.id)].avg_daily_forecast
    shortage_days_averted = int(round(qty / rec_daily)) if rec_daily > 0.0 else 0
    impact_score = round(
        _CRIT_WEIGHTS[med.criticality] * urgency_weight * (float(shortage_days_averted) + float(waste_avoided)),
        2,
    )
    return RedistributionProposal(
        id="REDIST-000", medicine_id=med.id, medicine_name=med.name,
        from_facility_id=don_fid, from_facility_name=state.facilities[don_fid].name,
        to_facility_id=rec_fid, to_facility_name=state.facilities[rec_fid].name,
        qty=qty, batch_ids=batch_ids, transit_days=transit_days, distance_km=dist_km,
        shortage_days_averted=shortage_days_averted, waste_units_avoided=waste_avoided,
        cost_saved=round(qty * med.unit_cost, 2), impact_score=impact_score, status="PENDING_APPROVAL",
    )


def generate_redistribution_proposals(
    store: SupplyStore,
    max_vehicle_load: int = DEFAULT_MAX_VEHICLE_LOAD_UNITS,
) -> list[RedistributionProposal]:
    """Run greedy inter-facility redistribution optimizer across all medicines."""
    state = _prepare_optimizer_state(store)
    crit_rank = {"A": 0, "B": 1, "C": 2}
    recipient_keys = sorted(
        [k for k, n in state.need_map.items() if n > 0],
        key=lambda k: (state.stockouts[k].days_to_stockout if state.stockouts[k].days_to_stockout is not None else 9999, crit_rank[state.medicines[k[1]].criticality], -state.need_map[k]),
    )
    route_cap: dict[tuple[str, str], int] = defaultdict(lambda: max_vehicle_load)
    proposals: list[RedistributionProposal] = []
    for rec_fid, mid in recipient_keys:
        med = state.medicines[mid]
        rec_days = state.stockouts[(rec_fid, mid)].days_to_stockout
        urgency_weight = (10.0 / float(max(0, rec_days) + 1)) if rec_days is not None else 0.25
        desired = _round_up_pack(state.need_map[(rec_fid, mid)], med.pack_size)
        while desired >= med.pack_size and (best := _select_best_donor_candidate(store, state, rec_fid, med, desired, route_cap)) is not None:
            _, don_fid, qty, batch_ids, *_ = best
            _apply_virtual_allocation(state, don_fid, rec_fid, mid, qty, batch_ids)
            route_cap[(don_fid, rec_fid)] -= qty
            desired -= qty
            proposals.append(_build_proposal_record(state, best, rec_fid, med, urgency_weight))

    ranked = sorted(proposals, key=lambda p: (-p.impact_score, p.transit_days, p.distance_km, p.medicine_id, p.from_facility_id, p.to_facility_id))
    return [proposal.model_copy(update={"id": f"REDIST-{idx:03d}"}) for idx, proposal in enumerate(ranked, start=1)]
