"""Unit and integration tests for inter-facility redistribution optimization and approval."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.config import Settings
from app.data.generator import SyntheticDataset, build_distance_matrix
from app.data.store import SupplyStore, initialize_store
from app.engine.forecast import evaluate_facility_medicine, forecast_demand
from app.engine.redistribution import (
    compute_safety_stock,
    generate_redistribution_proposals,
)
from app.main import create_app
from app.models import DailyConsumption, Facility, InventoryBatch, Medicine


def _make_custom_store(
    *,
    facilities: list[Facility],
    medicines: list[Medicine],
    batches: list[InventoryBatch],
    daily_demand: dict[tuple[str, str], int],
    ref_date: date = date(2026, 12, 5),
) -> SupplyStore:
    """Build an isolated SupplyStore for deterministic constraint tests."""
    history: list[DailyConsumption] = []
    for fac in facilities:
        for med in medicines:
            qty = daily_demand.get((fac.id, med.id), 0)
            for i in range(40):
                history.append(
                    DailyConsumption(
                        date=ref_date - timedelta(days=40 - i),
                        facility_id=fac.id,
                        medicine_id=med.id,
                        qty=qty,
                    )
                )

    dataset = SyntheticDataset(
        reference_date=ref_date,
        facilities=facilities,
        medicines=medicines,
        batches=batches,
        in_transit_orders=[],
        consumption_history=history,
        distance_matrix=build_distance_matrix(facilities),
        surge_event={"facility_id": "NONE", "medicine_id": "NONE", "start_day_index": 0, "multiplier": 1.0},
    )
    return SupplyStore(seed=1, dataset=dataset)


def test_brief_example_proposes_b_to_a_transfer_of_medicine_x() -> None:
    """Brief scenario proposes B -> A transfer of MED-AMOX while donor stays above safety stock."""
    store = initialize_store(seed=42)
    proposals = store.list_proposals()

    b_to_a_amox = [
        p
        for p in proposals
        if p.medicine_id == "MED-AMOX"
        and p.from_facility_id == "FAC-B"
        and p.to_facility_id == "FAC-A"
    ]
    assert len(b_to_a_amox) >= 1
    prop = b_to_a_amox[0]
    assert proposals[0].id == "REDIST-001"
    assert proposals[0] == prop
    assert [p.impact_score for p in proposals] == sorted(
        [p.impact_score for p in proposals], reverse=True
    )
    assert prop.status == "PENDING_APPROVAL"
    assert prop.qty % 10 == 0
    assert prop.waste_units_avoided > 0
    assert prop.shortage_days_averted > 0
    assert prop.cost_saved > 0
    assert prop.impact_score > 0

    # Verify donor FAC-B remains well above its safety stock
    b_stock = sum(b.qty for b in store.get_inventory(facility_id="FAC-B", medicine_id="MED-AMOX"))
    b_fc = forecast_demand(store.get_consumption(facility_id="FAC-B", medicine_id="MED-AMOX"))
    b_safety = compute_safety_stock(b_fc.avg_daily_forecast, b_fc.residual_std, lead_time_days=5)
    assert (b_stock - prop.qty) >= b_safety


def test_no_transfer_of_batch_expiring_in_transit_or_unconsumable() -> None:
    """Batches expiring in transit or before recipient can consume them are never transferred."""
    ref = date(2026, 12, 5)
    facilities = [
        Facility(
            id="FAC-DON",
            name="Donor",
            type="district_hospital",
            city="Pune",
            lat=18.5204,
            lon=73.8567,
            storage_capacity=10000,
            cold_chain_capable=True,
        ),
        Facility(
            id="FAC-REC",
            name="Recipient",
            type="PHC",
            city="FarCity",
            lat=22.0,
            lon=78.0,
            storage_capacity=5000,
            cold_chain_capable=True,
        ),
    ]
    meds = [
        Medicine(
            id="MED-TEST",
            name="Test Med",
            unit="tabs",
            pack_size=10,
            unit_cost=1.0,
            cold_chain=False,
            lead_time_days=5,
            criticality="A",
        )
    ]
    # Distance > 550 km -> transit_days >= 2; batch expires in 2 days -> expires in transit!
    batches = [
        InventoryBatch(
            batch_id="LOT-SHORT",
            facility_id="FAC-DON",
            medicine_id="MED-TEST",
            qty=200,
            expiry_date=ref + timedelta(days=2),
            days_to_expiry=2,
        ),
        InventoryBatch(
            batch_id="LOT-REC",
            facility_id="FAC-REC",
            medicine_id="MED-TEST",
            qty=5,
            expiry_date=ref + timedelta(days=90),
            days_to_expiry=90,
        ),
    ]
    store = _make_custom_store(
        facilities=facilities,
        medicines=meds,
        batches=batches,
        daily_demand={("FAC-DON", "MED-TEST"): 2, ("FAC-REC", "MED-TEST"): 5},
    )
    assert store.list_proposals() == []


def test_cold_chain_constraints_enforced() -> None:
    """Cold-chain medicines require cold-chain capability on both ends and max transit 1 day."""
    ref = date(2026, 12, 5)
    fac_hub = Facility(
        id="FAC-1",
        name="Hub",
        type="district_hospital",
        city="Pune",
        lat=18.5204,
        lon=73.8567,
        storage_capacity=10000,
        cold_chain_capable=True,
    )
    fac_no_cold = Facility(
        id="FAC-2",
        name="No Cold PHC",
        type="PHC",
        city="Nearby",
        lat=18.6298,
        lon=73.7997,
        storage_capacity=5000,
        cold_chain_capable=False,
    )
    fac_far_cold = Facility(
        id="FAC-3",
        name="Far Cold Hospital",
        type="district_hospital",
        city="Nagpur",
        lat=21.1458,
        lon=79.0882,
        storage_capacity=10000,
        cold_chain_capable=True,
    )
    cold_med = Medicine(
        id="MED-COLD",
        name="Cold Insulin",
        unit="vials",
        pack_size=10,
        unit_cost=10.0,
        cold_chain=True,
        lead_time_days=5,
        criticality="A",
    )
    batches = [
        InventoryBatch(
            batch_id="LOT-H1",
            facility_id="FAC-1",
            medicine_id="MED-COLD",
            qty=400,
            expiry_date=ref + timedelta(days=120),
            days_to_expiry=120,
        ),
        InventoryBatch(
            batch_id="LOT-NC",
            facility_id="FAC-2",
            medicine_id="MED-COLD",
            qty=5,
            expiry_date=ref + timedelta(days=120),
            days_to_expiry=120,
        ),
        InventoryBatch(
            batch_id="LOT-FC",
            facility_id="FAC-3",
            medicine_id="MED-COLD",
            qty=5,
            expiry_date=ref + timedelta(days=120),
            days_to_expiry=120,
        ),
    ]
    store = _make_custom_store(
        facilities=[fac_hub, fac_no_cold, fac_far_cold],
        medicines=[cold_med],
        batches=batches,
        daily_demand={
            ("FAC-1", "MED-COLD"): 4,
            ("FAC-2", "MED-COLD"): 4,
            ("FAC-3", "MED-COLD"): 4,
        },
    )
    # Neither FAC-2 (no cold chain) nor FAC-3 (transit > 1 day) can receive cold-chain transfer
    assert store.list_proposals() == []


def test_max_vehicle_load_is_respected() -> None:
    """Total proposed units per route never exceeds configured max_vehicle_load."""
    store = initialize_store(seed=42)
    capped = generate_redistribution_proposals(store, max_vehicle_load=10)
    route_totals: dict[tuple[str, str], int] = {}
    for p in capped:
        key = (p.from_facility_id, p.to_facility_id)
        route_totals[key] = route_totals.get(key, 0) + p.qty
    assert all(total <= 10 for total in route_totals.values())


def test_redistribution_api_approve_refreshes_predictions_and_logs_audit() -> None:
    """Approving a proposal updates projected stock/predictions and records audit log."""
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        props_resp = client.get("/api/redistribution/proposals")
        assert props_resp.status_code == 200
        proposals = props_resp.json()
        assert len(proposals) >= 1

        b_to_a = next(
            p
            for p in proposals
            if p["medicine_id"] == "MED-AMOX"
            and p["from_facility_id"] == "FAC-B"
            and p["to_facility_id"] == "FAC-A"
        )

        # Before approval: FAC-A MED-AMOX is CRITICAL at ~4 days
        before_pred = client.get("/api/predictions/FAC-A/MED-AMOX").json()
        assert before_pred["stockout"]["status"] == "CRITICAL"

        # Approve B -> A transfer
        approve_resp = client.post(
            f"/api/redistribution/proposals/{b_to_a['id']}/approve",
            json={
                "approver_name": "Dr. Priya Rao",
                "reason": "Prevent critical stockout at Facility A and save expiring stock.",
            },
        )
        assert approve_resp.status_code == 200
        assert approve_resp.json()["status"] == "APPROVED"

        # Re-approving returns 409 Conflict
        dup_resp = client.post(
            f"/api/redistribution/proposals/{b_to_a['id']}/approve",
            json={"approver_name": "Dr. Priya Rao", "reason": "Duplicate click"},
        )
        assert dup_resp.status_code == 409

        # After approval: FAC-A MED-AMOX stockout prediction refreshes (no longer CRITICAL at ~4d)
        after_pred = client.get("/api/predictions/FAC-A/MED-AMOX").json()
        assert after_pred["stockout"]["in_transit_qty"] >= b_to_a["qty"]
        assert (
            after_pred["stockout"]["days_to_stockout"] is None
            or after_pred["stockout"]["days_to_stockout"]
            > before_pred["stockout"]["days_to_stockout"]
        )

        # Reject another proposal if available, and check 404 on unknown ID
        other = next((p for p in proposals if p["id"] != b_to_a["id"]), None)
        if other is not None:
            rej_resp = client.post(
                f"/api/redistribution/proposals/{other['id']}/reject",
                json={"approver_name": "Ops Lead", "reason": "Hold vehicle for emergency run"},
            )
            assert rej_resp.status_code == 200
            assert rej_resp.json()["status"] == "REJECTED"

        assert (
            client.post(
                "/api/redistribution/proposals/REDIST-999/approve",
                json={"approver_name": "Ops Lead", "reason": "Does not exist"},
            ).status_code
            == 404
        )

        audit_resp = client.get("/api/redistribution/audit-log")
        assert audit_resp.status_code == 200
        assert len(audit_resp.json()) >= 1
        assert audit_resp.json()[0]["action"] == "APPROVED"
