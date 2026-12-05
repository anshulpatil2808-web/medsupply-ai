"""Unit tests for deterministic synthetic data generation and SupplyStore."""

from __future__ import annotations

import numpy as np

from app.data.generator import (
    BRIEF_MEDICINE_MAPPING,
    generate_synthetic_dataset,
    haversine_km,
)
from app.data.store import initialize_store


def test_dataset_is_deterministic_and_seed_sensitive() -> None:
    """Same seed produces identical data; different seed alters consumption noise."""
    ds1 = generate_synthetic_dataset(seed=42)
    ds2 = generate_synthetic_dataset(seed=42)
    ds3 = generate_synthetic_dataset(seed=77)

    assert ds1.facilities == ds2.facilities
    assert ds1.medicines == ds2.medicines
    assert ds1.batches == ds2.batches
    assert ds1.in_transit_orders == ds2.in_transit_orders
    assert ds1.consumption_history == ds2.consumption_history
    assert ds1.distance_matrix == ds2.distance_matrix
    assert ds1.consumption_history != ds3.consumption_history


def test_facilities_medicines_batches_and_distances() -> None:
    """Verify 6 facilities, 12 medicines, 180-day history, batches, POs, and haversine."""
    ds = generate_synthetic_dataset(seed=42)
    assert len(ds.facilities) == 6
    assert {f.id for f in ds.facilities} >= {"FAC-A", "FAC-B", "FAC-C"}
    assert {f.type for f in ds.facilities} == {"district_hospital", "PHC", "CHC"}

    assert len(ds.medicines) == 12
    assert any(m.cold_chain for m in ds.medicines)
    assert {m.criticality for m in ds.medicines} == {"A", "B", "C"}

    assert len(ds.consumption_history) == 6 * 12 * 180
    assert any(b.days_to_expiry < 30 for b in ds.batches)
    assert any(b.days_to_expiry >= 150 for b in ds.batches)
    assert len(ds.in_transit_orders) >= 3

    assert len(ds.distance_matrix) == 6 * 6
    by_pair = {(d.from_facility_id, d.to_facility_id): d for d in ds.distance_matrix}
    assert by_pair[("FAC-A", "FAC-A")].distance_km == 0.0
    assert by_pair[("FAC-A", "FAC-A")].transit_days == 0
    ab = by_pair[("FAC-A", "FAC-B")]
    assert ab.distance_km == haversine_km(18.5204, 73.8567, 18.6298, 73.7997)
    assert ab.distance_km > 0
    assert ab.transit_hours == round(ab.distance_km / 40.0, 2)
    assert ab.transit_days >= 1


def test_seasonal_spike_and_surge_event_present() -> None:
    """ORS/antimalarials show a seasonal spike and FAC-A/MED-CEFT shows a recent surge."""
    store = initialize_store(seed=42)

    ors_hist = store.get_consumption(facility_id="FAC-A", medicine_id="MED-ORS")
    baseline_ors = np.mean([r.qty for r in ors_hist[:50]])
    peak_ors = np.mean([r.qty for r in ors_hist[70:105]])
    assert peak_ors > baseline_ors * 1.25

    ceft_hist = store.get_consumption(facility_id="FAC-A", medicine_id="MED-CEFT")
    prior_ceft = np.mean([r.qty for r in ceft_hist[-45:-15]])
    surge_ceft = np.mean([r.qty for r in ceft_hist[-14:]])
    assert surge_ceft > prior_ceft * 1.8


def test_brief_example_exact_values_and_b_expiry_waste() -> None:
    """Brief example stock totals and B's expiring Medicine X batch hold exactly."""
    store = initialize_store(seed=42)
    med_x = BRIEF_MEDICINE_MAPPING["X"]
    med_y = BRIEF_MEDICINE_MAPPING["Y"]
    med_z = BRIEF_MEDICINE_MAPPING["Z"]

    def total_qty(fid: str, mid: str) -> int:
        return sum(b.qty for b in store.get_inventory(facility_id=fid, medicine_id=mid))

    # Medicine X -> A=5, B=100, C=20
    assert total_qty("FAC-A", med_x) == 5
    assert total_qty("FAC-B", med_x) == 100
    assert total_qty("FAC-C", med_x) == 20

    # Medicine Y -> A=80, B=10, C=15
    assert total_qty("FAC-A", med_y) == 80
    assert total_qty("FAC-B", med_y) == 10
    assert total_qty("FAC-C", med_y) == 15

    # Medicine Z -> A=20, B=15, C=120
    assert total_qty("FAC-A", med_z) == 20
    assert total_qty("FAC-B", med_z) == 15
    assert total_qty("FAC-C", med_z) == 120

    # B's Medicine X includes a batch expiring before B can consume it
    b_batches = store.get_inventory(facility_id="FAC-B", medicine_id=med_x)
    expiring_batch = min(b_batches, key=lambda b: b.days_to_expiry)
    b_cons_30d = store.get_consumption(facility_id="FAC-B", medicine_id=med_x, days=30)
    b_avg_daily = float(np.mean([c.qty for c in b_cons_30d]))
    consumable_before_expiry = b_avg_daily * expiring_batch.days_to_expiry
    assert expiring_batch.days_to_expiry < 30
    assert expiring_batch.qty > consumable_before_expiry


def test_store_typed_accessors() -> None:
    """SupplyStore typed accessors return expected records and handle missing IDs."""
    store = initialize_store(seed=42)
    assert store.get_facility("FAC-A") is not None
    assert store.get_facility("FAC-MISSING") is None
    assert store.get_medicine("MED-AMOX") is not None
    assert store.get_medicine("MED-MISSING") is None
    assert len(store.get_distance_matrix()) == 36
    assert store.get_transit_info("FAC-A", "FAC-C") is not None
    assert store.get_transit_info("FAC-A", "NOPE") is None
    assert len(store.get_in_transit_orders(facility_id="FAC-A")) >= 1
