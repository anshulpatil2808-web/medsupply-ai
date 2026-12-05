"""Integration tests for data API endpoints (/api/facilities, /medicines, /inventory, /consumption)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _client() -> TestClient:
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    return TestClient(create_app(custom_settings=settings))


def test_facilities_and_medicines_endpoints() -> None:
    """GET /api/facilities and /api/medicines return all simulated catalog entities."""
    with _client() as client:
        fac_resp = client.get("/api/facilities")
        assert fac_resp.status_code == 200
        facilities = fac_resp.json()
        assert len(facilities) == 6
        assert any(f["id"] == "FAC-A" and f["type"] == "district_hospital" for f in facilities)

        med_resp = client.get("/api/medicines")
        assert med_resp.status_code == 200
        medicines = med_resp.json()
        assert len(medicines) == 12
        assert any(m["id"] == "MED-INSU" and m["cold_chain"] is True for m in medicines)


def test_inventory_endpoint_filters_and_brief_values() -> None:
    """GET /api/inventory supports blank/specific filters and returns brief totals."""
    with _client() as client:
        # Blank query params as in /api/inventory?facility_id=&medicine_id=
        all_inv = client.get("/api/inventory?facility_id=&medicine_id=")
        assert all_inv.status_code == 200
        assert all_inv.json()["total_on_hand"] > 0
        assert all_inv.json()["total_in_transit"] > 0

        b_amox = client.get("/api/inventory?facility_id=FAC-B&medicine_id=MED-AMOX")
        assert b_amox.status_code == 200
        assert b_amox.json()["total_on_hand"] == 100

        a_amox = client.get("/api/inventory?facility_id=FAC-A&medicine_id=MED-AMOX")
        assert a_amox.status_code == 200
        assert a_amox.json()["total_on_hand"] == 5
        assert a_amox.json()["total_in_transit"] == 0

        d_para = client.get("/api/inventory?facility_id=FAC-D&medicine_id=MED-PARA")
        assert d_para.status_code == 200
        assert d_para.json()["total_in_transit"] == 200

        c_artl = client.get("/api/inventory?facility_id=FAC-C&medicine_id=MED-ARTL")
        assert c_artl.status_code == 200
        assert c_artl.json()["total_on_hand"] == 120


def test_consumption_endpoint_and_validation() -> None:
    """GET /api/consumption filters by facility, medicine, and trailing days."""
    with _client() as client:
        full_hist = client.get("/api/consumption?facility_id=FAC-A&medicine_id=MED-ORS&days=")
        assert full_hist.status_code == 200
        assert len(full_hist.json()) == 180

        last_30 = client.get("/api/consumption?facility_id=FAC-A&medicine_id=MED-ORS&days=30")
        assert last_30.status_code == 200
        assert len(last_30.json()) == 30

        # Validation & 404 checks
        assert client.get("/api/inventory?facility_id=FAC-NOPE").status_code == 404
        assert client.get("/api/inventory?medicine_id=MED-NOPE").status_code == 404
        assert client.get("/api/inventory?facility_id=bad$id").status_code == 422
        assert client.get("/api/consumption?days=0").status_code == 422
        assert client.get("/api/consumption?days=999").status_code == 422
