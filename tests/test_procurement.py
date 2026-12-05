"""Unit and integration tests for procurement recommendations and CSV export."""

from __future__ import annotations

import csv
from datetime import date, timedelta
import io

from fastapi.testclient import TestClient

from app.config import Settings
from app.data.generator import SyntheticDataset, build_distance_matrix
from app.data.store import SupplyStore, initialize_store
from app.engine.procurement import (
    compute_procurement_metrics,
    evaluate_procurement_recommendations,
)
from app.main import create_app
from app.models import (
    DailyConsumption,
    Facility,
    InTransitOrder,
    InventoryBatch,
    Medicine,
)


def test_procurement_formulas_hand_computed_example() -> None:
    """Verify exact safety_stock, reorder_point, target_stock, and pack-rounded order_qty."""
    # avg=10.0, sigma=4.0, L=4, criticality="A" (z=2.05), pack_size=10
    # safety_stock = 2.05 * 4.0 * sqrt(4) = 16.40
    # reorder_point = 10.0 * 4 + 16.40 = 56.40
    # target_stock = 10.0 * (4 + 14) + 16.40 = 196.40
    # stock=50, in_transit=20, approved=0, expiring=0 -> shortfall = 126.40 -> ceil/10 = 130
    safety, rop, target, order_qty = compute_procurement_metrics(
        avg_daily_demand=10.0,
        demand_std=4.0,
        lead_time_days=4,
        criticality="A",
        stock_on_hand=50,
        in_transit_qty=20,
        approved_transfers_qty=0,
        expiring_unconsumed_qty=0,
        pack_size=10,
    )
    assert safety == 16.4
    assert rop == 56.4
    assert target == 196.4
    assert order_qty == 130


def test_no_order_when_stock_is_sufficient() -> None:
    """When stock_on_hand + in_transit meets or exceeds target_stock, order_qty is 0."""
    _, _, target, order_qty = compute_procurement_metrics(
        avg_daily_demand=10.0,
        demand_std=4.0,
        lead_time_days=4,
        criticality="B",
        stock_on_hand=220,
        in_transit_qty=0,
        approved_transfers_qty=0,
        expiring_unconsumed_qty=0,
        pack_size=10,
    )
    assert target < 220
    assert order_qty == 0


def test_approved_transfers_reduce_order_quantity() -> None:
    """Approved incoming transfers reduce the recommended order quantity."""
    _, _, _, qty_without_transfer = compute_procurement_metrics(
        avg_daily_demand=10.0,
        demand_std=4.0,
        lead_time_days=4,
        criticality="A",
        stock_on_hand=50,
        in_transit_qty=20,
        approved_transfers_qty=0,
        expiring_unconsumed_qty=0,
        pack_size=10,
    )
    _, _, _, qty_with_transfer = compute_procurement_metrics(
        avg_daily_demand=10.0,
        demand_std=4.0,
        lead_time_days=4,
        criticality="A",
        stock_on_hand=50,
        in_transit_qty=20,
        approved_transfers_qty=30,
        expiring_unconsumed_qty=0,
        pack_size=10,
    )
    assert qty_without_transfer == 130
    assert qty_with_transfer == 100
    assert qty_with_transfer < qty_without_transfer

    # End-to-end store check: an approved incoming transfer reduces facility order_qty
    ref = date(2026, 12, 5)
    fac = Facility(
        id="FAC-SOLO",
        name="Solo Clinic",
        type="PHC",
        city="Pune",
        lat=18.52,
        lon=73.85,
        storage_capacity=5000,
    )
    med = Medicine(
        id="MED-SOLO",
        name="Ceftriaxone Inj 1g",
        unit="vials",
        pack_size=10,
        unit_cost=2.40,
        cold_chain=False,
        lead_time_days=4,
        criticality="A",
    )
    history = [
        DailyConsumption(
            date=ref - timedelta(days=40 - i),
            facility_id="FAC-SOLO",
            medicine_id="MED-SOLO",
            qty=10,
        )
        for i in range(40)
    ]
    batches = [
        InventoryBatch(
            batch_id="LOT-S1",
            facility_id="FAC-SOLO",
            medicine_id="MED-SOLO",
            qty=20,
            expiry_date=ref + timedelta(days=120),
            days_to_expiry=120,
        )
    ]
    ds_no_xfer = SyntheticDataset(
        reference_date=ref,
        facilities=[fac],
        medicines=[med],
        batches=batches,
        in_transit_orders=[],
        consumption_history=history,
        distance_matrix=build_distance_matrix([fac]),
        surge_event={"facility_id": "NONE", "medicine_id": "NONE", "start_day_index": 0, "multiplier": 1.0},
    )
    store_before = SupplyStore(seed=1, dataset=ds_no_xfer)
    rec_before = evaluate_procurement_recommendations(store_before).recommendations[0]

    ds_with_xfer = SyntheticDataset(
        reference_date=ref,
        facilities=[fac],
        medicines=[med],
        batches=batches,
        in_transit_orders=[
            InTransitOrder(
                po_id="XFER-REDIST-001",
                facility_id="FAC-SOLO",
                medicine_id="MED-SOLO",
                qty=50,
                order_date=ref,
                expected_arrival_date=ref + timedelta(days=1),
                days_until_arrival=1,
                supplier_name="Transfer from Donor",
            )
        ],
        consumption_history=history,
        distance_matrix=build_distance_matrix([fac]),
        surge_event={"facility_id": "NONE", "medicine_id": "NONE", "start_day_index": 0, "multiplier": 1.0},
    )
    store_after = SupplyStore(seed=1, dataset=ds_with_xfer)
    rec_after = evaluate_procurement_recommendations(store_after).recommendations[0]
    assert rec_after.approved_transfers_qty == 50
    assert rec_after.order_qty == rec_before.order_qty - 50


def test_redistribution_covered_facility_excluded_from_procurement() -> None:
    """Facility A MED-AMOX is covered by B->A redistribution and not double-ordered."""
    store = initialize_store(seed=42)
    proc = evaluate_procurement_recommendations(store)
    a_amox = [
        r
        for r in proc.recommendations
        if r.facility_id == "FAC-A" and r.medicine_id == "MED-AMOX"
    ]
    assert a_amox == []


def test_procurement_api_and_csv_export() -> None:
    """GET /api/procurement/recommendations and purchase-order.csv return valid output."""
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        resp = client.get("/api/procurement/recommendations")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_recommendations"] >= 1
        assert len(body["consolidated_purchase_orders"]) >= 1

        csv_resp = client.get("/api/procurement/purchase-order.csv")
        assert csv_resp.status_code == 200
        assert csv_resp.headers["content-type"].startswith("text/csv")
        assert "purchase-order.csv" in csv_resp.headers["content-disposition"]

        rows = list(csv.reader(io.StringIO(csv_resp.text)))
        assert rows[0][0] == "po_reference"
        assert "unit_cost_inr" in rows[0]
        assert "estimated_cost_inr" in rows[0]
        assert len(rows) == body["total_recommendations"] + 1
