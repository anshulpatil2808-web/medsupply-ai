"""Deterministic synthetic data generator for MedSupply AI.

Brief scenario mapping (documented for reproducibility):
- Medicine X -> MED-AMOX (Amoxicillin 500mg): A=5, B=100, C=20
- Medicine Y -> MED-ORS  (ORS Sachets):       A=80, B=10, C=15
- Medicine Z -> MED-ARTL (Artemether-Lumefantrine): A=20, B=15, C=120
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Any

import numpy as np

from app.models import (
    DailyConsumption,
    Facility,
    FacilityDistance,
    InTransitOrder,
    InventoryBatch,
    Medicine,
)

DEFAULT_REFERENCE_DATE = date(2026, 12, 5)
AVERAGE_TRANSIT_SPEED_KMH = 40.0
OPERATING_HOURS_PER_DAY = 8.0

BRIEF_MEDICINE_MAPPING: dict[str, str] = {
    "X": "MED-AMOX",
    "Y": "MED-ORS",
    "Z": "MED-ARTL",
}

BRIEF_STOCK_OVERRIDES: dict[tuple[str, str], int] = {
    ("FAC-A", "MED-AMOX"): 5,
    ("FAC-B", "MED-AMOX"): 100,
    ("FAC-C", "MED-AMOX"): 20,
    ("FAC-A", "MED-ORS"): 80,
    ("FAC-B", "MED-ORS"): 10,
    ("FAC-C", "MED-ORS"): 15,
    ("FAC-A", "MED-ARTL"): 20,
    ("FAC-B", "MED-ARTL"): 15,
    ("FAC-C", "MED-ARTL"): 120,
}

_FACILITY_TYPE_MULTIPLIER: dict[str, float] = {
    "district_hospital": 1.6,
    "CHC": 0.9,
    "PHC": 0.45,
}

_FACILITY_SPECS: tuple[dict[str, Any], ...] = (
    {"id": "FAC-A", "name": "Facility A - Central District Hospital", "type": "district_hospital", "city": "Pune", "lat": 18.5204, "lon": 73.8567, "storage_capacity": 50000},
    {"id": "FAC-B", "name": "Facility B - Pimpri CHC", "type": "CHC", "city": "Pimpri-Chinchwad", "lat": 18.6298, "lon": 73.7997, "storage_capacity": 25000},
    {"id": "FAC-C", "name": "Facility C - Talegaon PHC", "type": "PHC", "city": "Talegaon", "lat": 18.7376, "lon": 73.6746, "storage_capacity": 12000},
    {"id": "FAC-D", "name": "Facility D - Satara District Hospital", "type": "district_hospital", "city": "Satara", "lat": 17.6805, "lon": 74.0183, "storage_capacity": 45000},
    {"id": "FAC-E", "name": "Facility E - Baramati CHC", "type": "CHC", "city": "Baramati", "lat": 18.1510, "lon": 74.5777, "storage_capacity": 22000},
    {"id": "FAC-F", "name": "Facility F - Lonavala PHC", "type": "PHC", "city": "Lonavala", "lat": 18.7557, "lon": 73.4091, "storage_capacity": 10000, "cold_chain_capable": False},
)

_MEDICINE_SPECS: tuple[dict[str, Any], ...] = (
    {"id": "MED-AMOX", "name": "Amoxicillin 500mg", "unit": "capsules", "pack_size": 10, "unit_cost": 3.50, "cold_chain": False, "lead_time_days": 5, "criticality": "A"},
    {"id": "MED-PARA", "name": "Paracetamol 500mg", "unit": "tablets", "pack_size": 100, "unit_cost": 1.20, "cold_chain": False, "lead_time_days": 4, "criticality": "B"},
    {"id": "MED-METF", "name": "Metformin 500mg", "unit": "tablets", "pack_size": 100, "unit_cost": 1.80, "cold_chain": False, "lead_time_days": 5, "criticality": "B"},
    {"id": "MED-ORS", "name": "ORS Sachets", "unit": "sachets", "pack_size": 50, "unit_cost": 18.00, "cold_chain": False, "lead_time_days": 4, "criticality": "A"},
    {"id": "MED-INSU", "name": "Insulin (Cold-Chain)", "unit": "vials", "pack_size": 10, "unit_cost": 380.00, "cold_chain": True, "lead_time_days": 7, "criticality": "A"},
    {"id": "MED-OXYT", "name": "Oxytocin (Cold-Chain)", "unit": "ampoules", "pack_size": 10, "unit_cost": 32.00, "cold_chain": True, "lead_time_days": 6, "criticality": "A"},
    {"id": "MED-CEFT", "name": "Ceftriaxone Inj 1g", "unit": "vials", "pack_size": 10, "unit_cost": 55.00, "cold_chain": False, "lead_time_days": 6, "criticality": "A"},
    {"id": "MED-SALB", "name": "Salbutamol Inhaler", "unit": "inhalers", "pack_size": 10, "unit_cost": 145.00, "cold_chain": False, "lead_time_days": 5, "criticality": "A"},
    {"id": "MED-AMLO", "name": "Amlodipine 5mg", "unit": "tablets", "pack_size": 100, "unit_cost": 1.50, "cold_chain": False, "lead_time_days": 5, "criticality": "C"},
    {"id": "MED-AZIT", "name": "Azithromycin 500mg", "unit": "tablets", "pack_size": 30, "unit_cost": 19.00, "cold_chain": False, "lead_time_days": 5, "criticality": "B"},
    {"id": "MED-IFA", "name": "Iron-Folic Acid", "unit": "tablets", "pack_size": 100, "unit_cost": 0.90, "cold_chain": False, "lead_time_days": 4, "criticality": "C"},
    {"id": "MED-ARTL", "name": "Artemether-Lumefantrine", "unit": "blister_packs", "pack_size": 24, "unit_cost": 95.00, "cold_chain": False, "lead_time_days": 6, "criticality": "A"},
)

_MEDICINE_BASE_DEMAND: dict[str, float] = {
    "MED-AMOX": 6.0, "MED-PARA": 28.0, "MED-METF": 16.0, "MED-ORS": 10.0,
    "MED-INSU": 4.0, "MED-OXYT": 3.5, "MED-CEFT": 5.0, "MED-SALB": 4.5,
    "MED-AMLO": 14.0, "MED-AZIT": 7.5, "MED-IFA": 24.0, "MED-ARTL": 5.5,
}

_WEEKDAY_WEIGHTS: tuple[float, ...] = (1.15, 1.12, 1.05, 1.05, 1.10, 0.92, 0.65)


@dataclass(frozen=True)
class SyntheticDataset:
    """Deterministic in-memory snapshot of simulated supply-network records."""

    reference_date: date
    facilities: list[Facility]
    medicines: list[Medicine]
    batches: list[InventoryBatch]
    in_transit_orders: list[InTransitOrder]
    consumption_history: list[DailyConsumption]
    distance_matrix: list[FacilityDistance]
    surge_event: dict[str, str | int | float]


def build_facilities() -> list[Facility]:
    """Return the 6 simulated facilities including Facility A, B, and C from the brief."""
    return [Facility(**spec) for spec in _FACILITY_SPECS]


def build_medicines() -> list[Medicine]:
    """Return the 12 essential medicines tracked across the supply network."""
    return [Medicine(**spec) for spec in _MEDICINE_SPECS]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    earth_radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi, d_lambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return round(earth_radius_km * c, 2)


def build_distance_matrix(facilities: list[Facility]) -> list[FacilityDistance]:
    """Compute pairwise haversine distances and transit days at 40 km/h average speed."""
    entries: list[FacilityDistance] = []
    for src in facilities:
        for dst in facilities:
            if src.id == dst.id:
                entries.append(
                    FacilityDistance(from_facility_id=src.id, to_facility_id=dst.id, distance_km=0.0, transit_hours=0.0, transit_days=0)
                )
                continue
            dist_km = haversine_km(src.lat, src.lon, dst.lat, dst.lon)
            transit_hours = round(dist_km / AVERAGE_TRANSIT_SPEED_KMH, 2)
            transit_days = max(1, int(math.ceil(transit_hours / OPERATING_HOURS_PER_DAY)))
            entries.append(
                FacilityDistance(from_facility_id=src.id, to_facility_id=dst.id, distance_km=dist_km, transit_hours=transit_hours, transit_days=transit_days)
            )
    return entries


def _pair_base_demand(facility: Facility, medicine: Medicine) -> float:
    """Return baseline daily demand calibrated for realistic brief scenarios."""
    if facility.id == "FAC-B" and medicine.id == "MED-AMOX":
        return 2.4
    if facility.id == "FAC-A" and medicine.id == "MED-AMOX":
        return 1.25
    return _MEDICINE_BASE_DEMAND[medicine.id] * _FACILITY_TYPE_MULTIPLIER[facility.type]


def _compute_daily_expected_demand(
    *,
    rng: np.random.Generator,
    facility_id: str,
    medicine_id: str,
    base: float,
    day_idx: int,
    weekday: int,
    trend_slope: float,
    surge_start_offset: int,
) -> float:
    """Compute noisy daily Poisson rate incorporating weekday, seasonal, and surge effects."""
    seasonal = (
        1.0 + 0.85 * math.sin((day_idx - 60) / 55.0 * math.pi)
        if medicine_id in ("MED-ORS", "MED-ARTL") and 60 <= day_idx <= 115
        else 1.0
    )
    surge = 4.0 if facility_id == "FAC-A" and medicine_id == "MED-CEFT" and day_idx >= surge_start_offset else 1.0
    noise = max(0.55, min(1.55, float(rng.normal(loc=1.0, scale=0.12))))
    return max(0.5, base * _WEEKDAY_WEIGHTS[weekday] * (1.0 + trend_slope * day_idx) * seasonal * surge * noise)


def _simulate_pair_consumption(
    rng: np.random.Generator,
    facility: Facility,
    medicine: Medicine,
    history_days: int,
    reference_date: date,
    surge_start_offset: int,
) -> tuple[list[DailyConsumption], float]:
    """Simulate daily demand series for one facility-medicine pair."""
    base = _pair_base_demand(facility, medicine)
    trend_slope = float(rng.uniform(-0.0005, 0.0012))
    min_qty = 0 if (facility.id == "FAC-A" and medicine.id == "MED-AMOX") else 1
    records: list[DailyConsumption] = []
    daily_qtys: list[int] = []
    for day_idx in range(history_days):
        current_date = reference_date - timedelta(days=history_days - day_idx)
        mean_qty = _compute_daily_expected_demand(
            rng=rng, facility_id=facility.id, medicine_id=medicine.id, base=base,
            day_idx=day_idx, weekday=current_date.weekday(), trend_slope=trend_slope,
            surge_start_offset=surge_start_offset,
        )
        qty = int(max(min_qty, rng.poisson(lam=mean_qty)))
        daily_qtys.append(qty)
        records.append(DailyConsumption(date=current_date, facility_id=facility.id, medicine_id=medicine.id, qty=qty))
    return records, float(np.mean(daily_qtys[-30:]))


def _build_pair_lot_specs(
    rng: np.random.Generator,
    facility: Facility,
    medicine: Medicine,
    avg_daily: float,
) -> list[tuple[int, int]]:
    """Return `(qty, days_to_expiry)` lot specifications for one facility-medicine pair."""
    key = (facility.id, medicine.id)
    if key in BRIEF_STOCK_OVERRIDES:
        total_qty = BRIEF_STOCK_OVERRIDES[key]
        if key == ("FAC-B", "MED-AMOX"):
            return [(80, 22), (20, 165)]
        if total_qty >= 40:
            first = int(round(total_qty * 0.4))
            return [(first, 45), (total_qty - first, 180)]
        return [(total_qty, 95)]

    cover_days = float(rng.uniform(10.0, 32.0))
    if key == ("FAC-D", "MED-INSU"):
        cover_days = 36.0
    elif key == ("FAC-A", "MED-CEFT"):
        cover_days = 4.0
    total_qty = max(4, int(round(avg_daily * cover_days)))
    near_exp = key in {("FAC-D", "MED-INSU"), ("FAC-D", "MED-PARA"), ("FAC-E", "MED-METF")}
    first_qty = max(1, int(round(total_qty * 0.55)))
    second_qty = max(0, total_qty - first_qty)
    first_dte = int(rng.integers(14, 28)) if near_exp else int(rng.integers(45, 140))
    specs = [(first_qty, first_dte)]
    if second_qty > 0:
        specs.append((second_qty, int(rng.integers(150, 320))))
    return specs


def _build_in_transit_orders(reference_date: date) -> list[InTransitOrder]:
    """Return deterministic open supplier purchase orders currently in transit."""
    return [
        InTransitOrder(
            po_id="PO-2026-101", facility_id="FAC-D", medicine_id="MED-PARA", qty=200,
            order_date=reference_date - timedelta(days=1), expected_arrival_date=reference_date + timedelta(days=3),
            days_until_arrival=3, supplier_name="MedCore Pharma Distributors",
        ),
        InTransitOrder(
            po_id="PO-2026-102", facility_id="FAC-B", medicine_id="MED-ORS", qty=150,
            order_date=reference_date - timedelta(days=2), expected_arrival_date=reference_date + timedelta(days=2),
            days_until_arrival=2, supplier_name="HealthBridge Generics",
        ),
        InTransitOrder(
            po_id="PO-2026-103", facility_id="FAC-A", medicine_id="MED-CEFT", qty=80,
            order_date=reference_date - timedelta(days=2), expected_arrival_date=reference_date + timedelta(days=4),
            days_until_arrival=4, supplier_name="Apex Sterile Supplies",
        ),
    ]


def _generate_network_consumption(
    rng: np.random.Generator,
    facilities: list[Facility],
    medicines: list[Medicine],
    history_days: int,
    reference_date: date,
    surge_start: int,
) -> tuple[list[DailyConsumption], dict[tuple[str, str], float]]:
    """Simulate full network daily demand series and return trailing 30d averages."""
    history: list[DailyConsumption] = []
    avg_demand: dict[tuple[str, str], float] = {}
    for facility in facilities:
        for medicine in medicines:
            series, avg = _simulate_pair_consumption(rng, facility, medicine, history_days, reference_date, surge_start)
            history.extend(series)
            avg_demand[(facility.id, medicine.id)] = avg
    return history, avg_demand


def _generate_network_batches(
    rng: np.random.Generator,
    facilities: list[Facility],
    medicines: list[Medicine],
    avg_demand: dict[tuple[str, str], float],
    reference_date: date,
) -> list[InventoryBatch]:
    """Generate lot-tracked FEFO inventory batches across all facilities and medicines."""
    batches: list[InventoryBatch] = []
    batch_seq = 1
    for facility in facilities:
        for medicine in medicines:
            for qty, dte in _build_pair_lot_specs(rng, facility, medicine, avg_demand[(facility.id, medicine.id)]):
                batches.append(
                    InventoryBatch(
                        batch_id=f"LOT-{batch_seq:04d}", facility_id=facility.id, medicine_id=medicine.id,
                        qty=qty, expiry_date=reference_date + timedelta(days=dte), days_to_expiry=dte,
                    )
                )
                batch_seq += 1
    return batches


def generate_synthetic_dataset(
    seed: int = 42,
    history_days: int = 180,
    reference_date: date = DEFAULT_REFERENCE_DATE,
) -> SyntheticDataset:
    """Generate a reproducible 180-day synthetic medicine supply dataset."""
    rng = np.random.default_rng(seed)
    facilities = build_facilities()
    medicines = build_medicines()
    surge_start = history_days - 7
    consumption_history, avg_demand = _generate_network_consumption(
        rng, facilities, medicines, history_days, reference_date, surge_start,
    )
    return SyntheticDataset(
        reference_date=reference_date,
        facilities=facilities,
        medicines=medicines,
        batches=_generate_network_batches(rng, facilities, medicines, avg_demand, reference_date),
        in_transit_orders=_build_in_transit_orders(reference_date),
        consumption_history=consumption_history,
        distance_matrix=build_distance_matrix(facilities),
        surge_event={"facility_id": "FAC-A", "medicine_id": "MED-CEFT", "start_day_index": surge_start, "multiplier": 4.0},
    )
