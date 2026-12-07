"""Edge-case unit and API tests (empty history, zero stock, all expired, no donors)."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.ai.explainer import ExplanationCache
from app.config import Settings
from app.data.generator import SyntheticDataset, build_distance_matrix
from app.data.store import SupplyStore
from app.engine.expiry import evaluate_expiry_risks, simulate_fefo_batches
from app.engine.forecast import detect_anomalies, forecast_demand, predict_stockout
from app.engine.procurement import evaluate_procurement_recommendations
from app.engine.redistribution import generate_redistribution_proposals
from app.main import create_app
from app.models import DailyConsumption, Facility, InventoryBatch, Medicine


def _make_fac(fid: str = "FAC-1", cold_chain: bool = True) -> Facility:
    return Facility(
        id=fid,
        name=f"Facility {fid}",
        type="PHC",
        city="Pune",
        lat=18.52,
        lon=73.85,
        storage_capacity=5000,
        cold_chain_capable=cold_chain,
    )


def _make_med(mid: str = "MED-1") -> Medicine:
    return Medicine(
        id=mid,
        name="Test Med",
        unit="tabs",
        pack_size=10,
        unit_cost=1.0,
        cold_chain=False,
        lead_time_days=5,
        criticality="A",
    )


def test_empty_history_and_zero_stock_edge_cases() -> None:
    """Empty history and zero stock produce safe, bounded forecast and stockout results."""
    empty_fc = forecast_demand([], horizon_days=14)
    assert empty_fc.daily_points == []
    assert empty_fc.avg_daily_forecast == 0.0
    assert empty_fc.backtest_mape == 0.0
    assert detect_anomalies([]) == []
    assert detect_anomalies(
        [DailyConsumption(date=date(2026, 12, 1), facility_id="F", medicine_id="M", qty=5)]
    ) == []

    pred_empty_zero = predict_stockout(stock_on_hand=0, in_transit=[], forecast=empty_fc)
    assert pred_empty_zero.status == "CRITICAL"
    assert pred_empty_zero.days_to_stockout == 0
    assert pred_empty_zero.probability_within_lead_time == 1.0

    ref = date(2026, 12, 5)
    hist = [
        DailyConsumption(date=ref - timedelta(days=20 - i), facility_id="F", medicine_id="M", qty=5)
        for i in range(20)
    ]
    fc = forecast_demand(hist, horizon_days=10)
    pred_zero = predict_stockout(stock_on_hand=0, in_transit=[], forecast=fc, lead_time_days=5)
    assert pred_zero.status == "CRITICAL"
    assert pred_zero.days_to_stockout == 0
    assert pred_zero.probability_within_lead_time == 1.0
    assert simulate_fefo_batches([], fc) == {}


def test_all_batches_expired_edge_case() -> None:
    """When all batches are expired (days_to_expiry <= 0), 100% becomes waste and PLAN_DISPOSAL."""
    ref = date(2026, 12, 5)
    fac, med = _make_fac(), _make_med()
    hist = [
        DailyConsumption(date=ref - timedelta(days=30 - i), facility_id=fac.id, medicine_id=med.id, qty=5)
        for i in range(30)
    ]
    expired_batches = [
        InventoryBatch(
            batch_id="LOT-EXPIRED-1",
            facility_id=fac.id,
            medicine_id=med.id,
            qty=40,
            expiry_date=ref - timedelta(days=1),
            days_to_expiry=-1,
        ),
        InventoryBatch(
            batch_id="LOT-EXPIRED-2",
            facility_id=fac.id,
            medicine_id=med.id,
            qty=20,
            expiry_date=ref,
            days_to_expiry=0,
        ),
    ]
    dataset = SyntheticDataset(
        reference_date=ref,
        facilities=[fac],
        medicines=[med],
        batches=expired_batches,
        in_transit_orders=[],
        consumption_history=hist,
        distance_matrix=build_distance_matrix([fac]),
        surge_event={"facility_id": "NONE", "medicine_id": "NONE", "start_day_index": 0, "multiplier": 1.0},
    )
    store = SupplyStore(seed=1, dataset=dataset)
    expiry_resp = evaluate_expiry_risks(store)

    assert expiry_resp.summary.total_batches_evaluated == 2
    assert expiry_resp.summary.total_projected_waste_units == 60
    assert expiry_resp.summary.high_risk_count == 2
    assert all(r.projected_units_consumed_before_expiry == 0 for r in expiry_resp.risks)
    assert all(r.recommended_action == "PLAN_DISPOSAL" for r in expiry_resp.risks)


def test_no_donors_available_triggers_procurement_fallback() -> None:
    """When no donor has surplus above safety stock, redistribution is empty and procurement runs."""
    ref = date(2026, 12, 5)
    fac1, fac2 = _make_fac("FAC-1"), _make_fac("FAC-2")
    med = _make_med("MED-1")
    hist = [
        DailyConsumption(date=ref - timedelta(days=30 - i), facility_id=fid, medicine_id=med.id, qty=10)
        for fid in ("FAC-1", "FAC-2")
        for i in range(30)
    ]
    # Both facilities critically low (5 units each) -> no donors available
    batches = [
        InventoryBatch(
            batch_id=f"LOT-{idx}",
            facility_id=fid,
            medicine_id=med.id,
            qty=5,
            expiry_date=ref + timedelta(days=120),
            days_to_expiry=120,
        )
        for idx, fid in enumerate(("FAC-1", "FAC-2"), start=1)
    ]
    dataset = SyntheticDataset(
        reference_date=ref,
        facilities=[fac1, fac2],
        medicines=[med],
        batches=batches,
        in_transit_orders=[],
        consumption_history=hist,
        distance_matrix=build_distance_matrix([fac1, fac2]),
        surge_event={"facility_id": "NONE", "medicine_id": "NONE", "start_day_index": 0, "multiplier": 1.0},
    )
    store = SupplyStore(seed=1, dataset=dataset)
    assert generate_redistribution_proposals(store) == []
    proc = evaluate_procurement_recommendations(store)
    assert proc.total_recommendations == 2


def test_cache_eviction_and_proposal_error_routes() -> None:
    """Verify ExplanationCache eviction/clear and proposal 404/409/status filter paths."""
    from app.models import AIExplainResponse, RecommendedAction

    cache = ExplanationCache(max_entries=1)
    sample = AIExplainResponse(
        summary="Test",
        why_shortage_may_occur=["Reason"],
        affected_facilities=["FAC-A"],
        recommended_actions=[
            RecommendedAction(action="Act", expected_impact="Impact", owner="Owner")
        ],
        confidence="high",
        caveats="None",
        source="rules",
        cached=False,
        fact_sheet_hash="abcd",
        facts_used={},
    )
    cache.set("k1", sample)
    cache.set("k2", sample)
    assert cache.get("k1") is None
    assert cache.get("k2") is not None
    cache.clear()
    assert cache.get("k2") is None

    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="10/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        pending = client.get("/api/redistribution/proposals?status=PENDING_APPROVAL").json()
        assert len(pending) >= 1
        pid = pending[0]["id"]

        assert (
            client.post(
                "/api/redistribution/proposals/REDIST-999/reject",
                json={"approver_name": "Ops Lead", "reason": "Missing"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/redistribution/proposals/{pid}/reject",
                json={"approver_name": "Ops Lead", "reason": "Hold stock"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/redistribution/proposals/{pid}/reject",
                json={"approver_name": "Ops Lead", "reason": "Duplicate"},
            ).status_code
            == 409
        )


def test_forecast_procurement_and_config_guard_branches(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Exercise remaining guard clauses across config, store, forecast, redistribution, and procurement."""
    import numpy as np
    import pytest

    from app.config import _parse_int, load_settings
    from app.data.store import initialize_store
    from app.engine.forecast import (
        _estimate_weekday_indices,
        _run_holt,
        evaluate_facility_medicine,
        simulate_what_if,
    )
    from app.engine.procurement import _compute_order_by_date, get_supplier_for_medicine
    from app.engine.redistribution import compute_safety_stock, forecast_sum_over_days
    from app.models import InTransitOrder, WhatIfRequest

    assert _parse_int("0", default=10, minimum=1) == 1
    env_file = tmp_path / ".env"
    env_file.write_text("SIMULATION_SEED=99\n", encoding="utf-8")
    monkeypatch.setenv("SIMULATION_SEED", "42")
    monkeypatch.setattr("app.config.ENV_PATH", env_file)
    assert load_settings().simulation_seed == 99

    with pytest.raises(ValueError, match="horizon_days"):
        forecast_demand([], horizon_days=0)
    assert np.allclose(_estimate_weekday_indices(np.zeros(7), np.arange(7)), np.ones(7))
    fitted, lvl, trnd = _run_holt(np.zeros(0), 0.2, 0.05)
    assert len(fitted) == 0 and lvl == 0.0 and trnd == 0.0

    ref = date(2026, 12, 5)
    hist = [DailyConsumption(date=ref - timedelta(days=20 - i), facility_id="F", medicine_id="M", qty=4) for i in range(20)]
    fc = forecast_demand(hist, horizon_days=10)
    early_po = InTransitOrder(
        po_id="PO-EARLY", facility_id="F", medicine_id="M", qty=50,
        order_date=ref - timedelta(days=3), expected_arrival_date=ref,
        days_until_arrival=1, supplier_name="Test",
    )
    pred_early = predict_stockout(stock_on_hand=10, in_transit=[early_po], forecast=fc, lead_time_days=4)
    assert pred_early.days_to_stockout is None or pred_early.days_to_stockout >= 10
    assert _compute_order_by_date(pred_early, 60, 0.0, 4, ref) == ref + timedelta(days=26)

    store = initialize_store(seed=42)
    assert store.get_proposal("REDIST-001") is not None
    assert store.get_proposal("REDIST-999") is None
    assert len(store.get_consumption(facility_id="FAC-A")) > 0
    assert len(store.get_consumption(medicine_id="MED-AMOX")) > 0
    with pytest.raises(KeyError):
        evaluate_facility_medicine(store, "FAC-MISSING", "MED-AMOX")
    custom_detail = evaluate_facility_medicine(store, "FAC-A", "MED-AMOX", horizon_days=15)
    assert len(custom_detail.forecast.daily_points) == 15

    assert compute_safety_stock(0.0, 1.0, 5) == 0
    assert forecast_sum_over_days(fc, 0) == 0.0
    assert forecast_sum_over_days(fc, 25) > forecast_sum_over_days(fc, 10)
    insu = store.get_medicine("MED-INSU")
    assert insu is not None and get_supplier_for_medicine(insu) == "ColdChain BioLogistics"

    what_if_resp = simulate_what_if(
        store,
        WhatIfRequest(facility_id="FAC-B", medicine_id="MED-AMOX", demand_change_pct=50.0, supplier_delay_days=2),
    )
    assert what_if_resp.transfer_diff_summary

    from app.engine.forecast import _ScenarioStoreView, _summarize_transfer_diffs
    from app.main import _validate_optional_days
    from app.models import RedistributionProposal

    assert _validate_optional_days(None) is None
    assert _validate_optional_days(7) == 7

    past_po = early_po.model_copy(update={"expected_arrival_date": ref - timedelta(days=1)})
    pred_past = predict_stockout(stock_on_hand=10, in_transit=[past_po], forecast=fc, lead_time_days=4)
    assert pred_past.in_transit_qty == 50

    sc_view = _ScenarioStoreView(
        store, target_facility_id="FAC-A", target_medicine_id="MED-AMOX",
        scaled_forecast=fc, supplier_delay_days=0,
    )
    assert sc_view.get_facility("FAC-A") is not None and sc_view.list_proposals(None) == []

    p1 = RedistributionProposal(
        id="R1", medicine_id="M1", medicine_name="Med", from_facility_id="FAC-B",
        from_facility_name="B", to_facility_id="FAC-A", to_facility_name="A", qty=30,
        batch_ids=["B1"], transit_days=1, distance_km=10.0, shortage_days_averted=5,
        waste_units_avoided=0, cost_saved=30.0, impact_score=10.0, status="PENDING_APPROVAL",
    )
    diffs = _summarize_transfer_diffs([p1], [p1.model_copy(update={"qty": 20})], "tabs")
    assert any("30 -> 20" in d for d in diffs)
