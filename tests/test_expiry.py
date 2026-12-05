"""Unit and integration tests for FEFO expiry simulation and GET /api/expiry/risks."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.config import Settings
from app.data.store import initialize_store
from app.engine.expiry import (
    classify_expiry_risk,
    evaluate_expiry_risks,
    recommend_expiry_action,
    simulate_fefo_batches,
)
from app.engine.forecast import forecast_demand
from app.main import create_app
from app.models import DailyConsumption, InventoryBatch


def _constant_forecast(daily_qty: int, horizon_days: int = 30):
    ref = date(2026, 12, 5)
    history = [
        DailyConsumption(
            date=ref - timedelta(days=30 - i),
            facility_id="FAC-T",
            medicine_id="MED-T",
            qty=daily_qty,
        )
        for i in range(30)
    ]
    return forecast_demand(history, horizon_days=horizon_days)


def test_batch_expiring_tomorrow_with_low_demand_produces_waste() -> None:
    """A batch expiring tomorrow (days_to_expiry=1) with low demand produces HIGH waste."""
    ref = date(2026, 12, 5)
    forecast = _constant_forecast(daily_qty=2)
    batch = InventoryBatch(
        batch_id="LOT-EXP-TOMORROW",
        facility_id="FAC-T",
        medicine_id="MED-T",
        qty=50,
        expiry_date=ref + timedelta(days=1),
        days_to_expiry=1,
    )
    outcomes = simulate_fefo_batches([batch], forecast)
    consumed, waste = outcomes["LOT-EXP-TOMORROW"]
    assert consumed == 2
    assert waste == 48
    assert classify_expiry_risk(1, waste) == "HIGH"


def test_fefo_consumes_earliest_expiry_first() -> None:
    """FEFO depletes earliest-expiring batch completely before touching later batches."""
    ref = date(2026, 12, 5)
    forecast = _constant_forecast(daily_qty=5)

    # Pass batches intentionally out of chronological order
    later_lot = InventoryBatch(
        batch_id="LOT-LATE",
        facility_id="FAC-T",
        medicine_id="MED-T",
        qty=40,
        expiry_date=ref + timedelta(days=20),
        days_to_expiry=20,
    )
    earlier_lot = InventoryBatch(
        batch_id="LOT-EARLY",
        facility_id="FAC-T",
        medicine_id="MED-T",
        qty=40,
        expiry_date=ref + timedelta(days=10),
        days_to_expiry=10,
    )

    outcomes = simulate_fefo_batches([later_lot, earlier_lot], forecast)
    # 5/day * 10 days = 50 capacity; LOT-EARLY (40) is consumed in days 1-8 with 0 waste,
    # and LOT-LATE (40) is consumed in days 9-16 with 0 waste.
    assert outcomes["LOT-EARLY"] == (40, 0)
    assert outcomes["LOT-LATE"] == (40, 0)

    # If LOT-EARLY holds 60 units, 50 consumed in 10d -> 10 wasted; LOT-LATE still consumes all 40 in days 11-18
    oversized_early = earlier_lot.model_copy(update={"qty": 60})
    outcomes2 = simulate_fefo_batches([later_lot, oversized_early], forecast)
    assert outcomes2["LOT-EARLY"] == (50, 10)
    assert outcomes2["LOT-LATE"] == (40, 0)


def test_facility_b_medicine_x_shows_projected_waste() -> None:
    """Brief scenario: Facility B Medicine X (MED-AMOX) has projected expiry waste."""
    store = initialize_store(seed=42)
    response = evaluate_expiry_risks(store)

    b_amox = [
        r
        for r in response.risks
        if r.facility_id == "FAC-B" and r.medicine_id == "MED-AMOX"
    ]
    assert len(b_amox) >= 2
    at_risk = [r for r in b_amox if r.projected_waste_units > 0]
    assert len(at_risk) == 1
    assert at_risk[0].batch_id == "LOT-0023"
    assert at_risk[0].risk_level == "HIGH"
    assert at_risk[0].days_to_expiry == 22
    assert at_risk[0].waste_value > 0
    assert at_risk[0].recommended_action == "TRANSFER"
    assert at_risk[0].transfer_target_facility_id == "FAC-A"
    assert "REDIST-001" in at_risk[0].action_rationale
    assert "₹" in at_risk[0].action_rationale


def test_action_priority_hierarchy() -> None:
    """Verify action selection priority: TRANSFER > USE_FIRST > RETURN_TO_SUPPLIER > PLAN_DISPOSAL."""
    # 1) Transfer
    act1, avoided1, tid1, _, _ = recommend_expiry_action(
        qty=100,
        days_to_expiry=15,
        consumed_before_expiry=20,
        projected_waste_units=80,
        unit_cost=2.0,
        cold_chain=False,
        supplier_return_allowed=True,
        transfer_candidate=("FAC-A", "Facility A", 60),
    )
    assert act1 == "TRANSFER"
    assert tid1 == "FAC-A"
    assert avoided1 == 120.0

    # 2) Use-first when no transfer candidate & >= 7d & >=15% consumed
    act2, avoided2, _, _, _ = recommend_expiry_action(
        qty=100,
        days_to_expiry=15,
        consumed_before_expiry=30,
        projected_waste_units=70,
        unit_cost=2.0,
        cold_chain=False,
        supplier_return_allowed=True,
        transfer_candidate=None,
    )
    assert act2 == "USE_FIRST"
    assert avoided2 == 70.0

    # 3) Return to supplier when local consumption < 15% and returnable
    act3, avoided3, _, _, _ = recommend_expiry_action(
        qty=100,
        days_to_expiry=15,
        consumed_before_expiry=5,
        projected_waste_units=95,
        unit_cost=2.0,
        cold_chain=False,
        supplier_return_allowed=True,
        transfer_candidate=None,
    )
    assert act3 == "RETURN_TO_SUPPLIER"
    assert avoided3 > 0

    # 4) Plan disposal when imminent or non-returnable
    act4, avoided4, _, _, _ = recommend_expiry_action(
        qty=50,
        days_to_expiry=3,
        consumed_before_expiry=2,
        projected_waste_units=48,
        unit_cost=2.0,
        cold_chain=True,
        supplier_return_allowed=False,
        transfer_candidate=None,
    )
    assert act4 == "PLAN_DISPOSAL"
    assert avoided4 == 0.0


def test_expiry_risks_api_endpoint() -> None:
    """GET /api/expiry/risks returns risks sorted by waste_value desc and summary."""
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        resp = client.get("/api/expiry/risks")
        assert resp.status_code == 200
        body = resp.json()

        waste_values = [r["waste_value"] for r in body["risks"]]
        assert waste_values == sorted(waste_values, reverse=True)
        assert body["summary"]["total_projected_waste_value"] > 0
        assert body["summary"]["total_avoidable_waste_value"] > 0
        assert body["summary"]["avoidance_rate_pct"] > 0
