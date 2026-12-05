"""Unit and integration tests for the MedSupply AI skeleton."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.ai.explainer import (
    build_deterministic_explanation,
    build_facility_medicine_fact_sheet,
    explain_facility_medicine,
)
from app.config import Settings, load_settings
from app.data.generator import generate_synthetic_dataset
from app.data.store import initialize_store
from app.engine.expiry import classify_expiry_risk, simulate_fefo_batches
from app.engine.forecast import compute_days_of_cover, compute_ewma_demand, forecast_demand
from app.engine.procurement import compute_order_quantity
from app.engine.redistribution import compute_transferable_surplus
from app.engine.risk import classify_stockout_risk
from app.main import create_app
from app.models import DailyConsumption, InventoryBatch


def test_config_loads_env_safely(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Settings loader reads env variables without hardcoded secrets."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("PORT", "bad-port")
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:8080")
    cfg = load_settings()
    assert cfg.gemini_api_key is None
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.port == 8080
    assert cfg.allowed_origins == ("http://localhost:8080",)


def test_data_generator_and_store_determinism() -> None:
    """Synthetic generator and store produce deterministic data from fixed seed."""
    ds1 = generate_synthetic_dataset(seed=42)
    ds2 = generate_synthetic_dataset(seed=42)
    assert ds1.batches == ds2.batches
    assert ds1.consumption_history == ds2.consumption_history

    store = initialize_store(seed=42)
    assert store.seed == 42
    assert len(store.dataset.facilities) == 6
    assert len(store.dataset.medicines) == 12


def test_engine_pure_functions() -> None:
    """Every engine module's pure helper functions behave as expected."""
    assert compute_ewma_demand([]) == 0.0
    assert compute_ewma_demand([10, 10, 10]) == 10.0
    assert compute_days_of_cover(100, 10.0) == 10.0
    assert compute_days_of_cover(100, 0.0) == 999.0

    assert classify_expiry_risk(15, 50) == "HIGH"
    assert classify_expiry_risk(45, 50) == "MEDIUM"
    assert classify_expiry_risk(120, 0) == "LOW"
    from datetime import date, timedelta
    ref = date(2026, 12, 5)
    fc = forecast_demand(
        [
            DailyConsumption(
                date=ref - timedelta(days=20 - i),
                facility_id="F",
                medicine_id="M",
                qty=10,
            )
            for i in range(20)
        ],
        horizon_days=10,
    )
    fefo = simulate_fefo_batches(
        [
            InventoryBatch(
                batch_id="L1",
                facility_id="F",
                medicine_id="M",
                qty=100,
                expiry_date=ref + timedelta(days=5),
                days_to_expiry=5,
            )
        ],
        fc,
    )
    assert fefo["L1"] == (50, 50)

    assert compute_transferable_surplus(300, 10.0, safe_cover_days=14) == 160
    assert compute_order_quantity(20, 10.0, lead_time_days=5, pack_size=10) == 190
    assert compute_order_quantity(500, 10.0, lead_time_days=5) == 0

    assert classify_stockout_risk(1.5, 5) == "critical"
    assert classify_stockout_risk(5.0, 5) == "high"
    assert classify_stockout_risk(9.0, 5) == "moderate"
    assert classify_stockout_risk(25.0, 5) == "low"


def test_explainer_rule_based_and_gemini_fallback() -> None:
    """Explainer works without a Gemini key and falls back cleanly on error."""
    store = initialize_store(seed=42)
    facts = build_facility_medicine_fact_sheet(store, "FAC-A", "MED-AMOX")
    rule_resp = build_deterministic_explanation(facts)
    assert "Facility A" in rule_resp.summary

    no_key_resp = explain_facility_medicine(
        store,
        "FAC-A",
        "MED-AMOX",
        gemini_api_key=None,
    )
    assert no_key_resp.source == "rules"

    class FakeModels:
        def generate_content(self, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "summary": "Facility A holds 5 capsules of Amoxicillin 500mg.",
                        "why_shortage_may_occur": ["Stock is 5 capsules."],
                        "affected_facilities": ["Facility A - Central District Hospital"],
                        "recommended_actions": [
                            {
                                "action": "Approve REDIST-001 for 20 capsules.",
                                "expected_impact": "Averts shortage.",
                                "owner": "Pharmacist",
                            }
                        ],
                        "confidence": "high",
                        "caveats": "Based on simulated data.",
                    }
                )
            )

    ok_resp = explain_facility_medicine(
        store,
        "FAC-A",
        "MED-AMOX",
        gemini_api_key="test-key",
        client_factory=lambda _k: SimpleNamespace(models=FakeModels()),
    )
    assert ok_resp.source == "gemini"
    assert "5 capsules" in ok_resp.summary

    def failing_factory(_k: str) -> SimpleNamespace:
        raise RuntimeError("Upstream error")

    fb_resp = explain_facility_medicine(
        store,
        "FAC-A",
        "MED-AMOX",
        gemini_api_key="test-key",
        client_factory=failing_factory,
    )
    assert fb_resp.source == "rules"


def test_api_health_and_static_index() -> None:
    """GET /api/health returns {"status":"ok"} and GET / serves static/index.html."""
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"

        index = client.get("/")
        assert index.status_code == 200
        assert "MedSupply AI" in index.text
