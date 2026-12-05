"""Unit and API tests for the non-mutating What-If Simulator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.data.store import initialize_store
from app.engine.forecast import simulate_what_if
from app.main import create_app
from app.models import WhatIfRequest


def _client() -> TestClient:
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="10/minute",
    )
    return TestClient(create_app(custom_settings=settings))


def test_what_if_zero_change_has_zero_deltas_and_does_not_mutate_store() -> None:
    """Zero demand/delay scenario yields zero deltas and leaves live store untouched."""
    store = initialize_store(seed=42)
    before_inv = store.get_inventory(facility_id="FAC-A", medicine_id="MED-AMOX")
    before_props = store.list_proposals()

    res = simulate_what_if(
        store,
        WhatIfRequest(
            facility_id="FAC-A",
            medicine_id="MED-AMOX",
            demand_change_pct=0.0,
            supplier_delay_days=0,
        ),
    )
    assert res.days_to_stockout_delta == 0
    assert res.probability_delta == 0.0
    assert res.status_changed is False
    assert res.order_qty_delta == 0
    assert store.get_inventory(facility_id="FAC-A", medicine_id="MED-AMOX") == before_inv
    assert store.list_proposals() == before_props


def test_what_if_demand_surge_and_supplier_delay_recompute_diffs() -> None:
    """Demand surge and supplier delay reduce days_to_stockout and raise procurement/risk."""
    store = initialize_store(seed=42)

    surge = simulate_what_if(
        store,
        WhatIfRequest(
            facility_id="FAC-A",
            medicine_id="MED-ORS",
            demand_change_pct=150.0,
            supplier_delay_days=5,
        ),
    )
    assert surge.simulated_stockout.avg_daily_forecast > surge.baseline_stockout.avg_daily_forecast
    assert (
        surge.simulated_stockout.days_to_stockout is not None
        and (
            surge.baseline_stockout.days_to_stockout is None
            or surge.simulated_stockout.days_to_stockout <= surge.baseline_stockout.days_to_stockout
        )
    )
    assert surge.simulated_order_qty >= surge.baseline_order_qty
    assert len(surge.transfer_diff_summary) >= 1


def test_what_if_api_endpoint_and_validation() -> None:
    """POST /api/simulate/what-if returns 200 diff, 404 on unknown ID, and 422 on bad bounds."""
    with _client() as client:
        resp = client.post(
            "/api/simulate/what-if",
            json={
                "facility_id": "FAC-B",
                "medicine_id": "MED-ORS",
                "demand_change_pct": 60.0,
                "supplier_delay_days": 4,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["facility_id"] == "FAC-B"
        assert body["medicine_id"] == "MED-ORS"
        assert body["simulated_stockout"]["avg_daily_forecast"] > body["baseline_stockout"]["avg_daily_forecast"]

        assert (
            client.post(
                "/api/simulate/what-if",
                json={"facility_id": "FAC-NOPE", "medicine_id": "MED-ORS"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/simulate/what-if",
                json={
                    "facility_id": "FAC-A",
                    "medicine_id": "MED-ORS",
                    "demand_change_pct": 999.0,
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/simulate/what-if",
                json={
                    "facility_id": "FAC-A",
                    "medicine_id": "MED-ORS",
                    "supplier_delay_days": -2,
                },
            ).status_code
            == 422
        )
