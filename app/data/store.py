"""In-memory supply repository loaded once at startup with precomputed caches."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Literal

from app.data.generator import SyntheticDataset, generate_synthetic_dataset
from app.engine.forecast import detect_anomalies, forecast_demand
from app.engine.redistribution import generate_redistribution_proposals
from app.models import (
    AnomalyPoint,
    AuditLogEntry,
    DailyConsumption,
    DemandForecast,
    ExpiryRisksResponse,
    Facility,
    FacilityDistance,
    FacilityMedicinePrediction,
    InTransitOrder,
    InventoryBatch,
    Medicine,
    ProcurementResponse,
    ProposalDecisionRequest,
    ProposalStatus,
    RedistributionProposal,
    RiskOverviewResponse,
    StockoutPrediction,
)


class ProposalNotFoundError(KeyError):
    """Raised when a redistribution proposal ID does not exist."""


class ProposalAlreadyReviewedError(ValueError):
    """Raised when attempting to approve/reject a non-pending proposal."""


class SupplyStore:
    """In-memory repository providing indexed read/write accessors and cached engine results."""

    def __init__(self, seed: int, dataset: SyntheticDataset) -> None:
        """Initialize indexed lookups, precompute forecasts, and generate proposals."""
        self.seed = seed
        self.dataset = dataset
        self._facility_by_id: dict[str, Facility] = {f.id: f for f in dataset.facilities}
        self._medicine_by_id: dict[str, Medicine] = {m.id: m for m in dataset.medicines}
        self._distance_by_pair: dict[tuple[str, str], FacilityDistance] = {
            (d.from_facility_id, d.to_facility_id): d for d in dataset.distance_matrix
        }
        self._consumption_by_pair = self._index_consumption(dataset.consumption_history)
        self._forecasts_cache: dict[tuple[str, str], DemandForecast] = {}
        self._anomalies_cache: dict[tuple[str, str], list[AnomalyPoint]] = {}
        self._precompute_baseline_analytics()

        self._stockouts_cache: list[StockoutPrediction] | None = None
        self._detail_cache: dict[tuple[str, str], FacilityMedicinePrediction] = {}
        self._expiry_cache: ExpiryRisksResponse | None = None
        self._procurement_cache: ProcurementResponse | None = None
        self._risk_overview_cache: RiskOverviewResponse | None = None
        self._audit_log: list[AuditLogEntry] = []
        self._proposals: list[RedistributionProposal] = generate_redistribution_proposals(self)

    @staticmethod
    def _index_consumption(
        history: list[DailyConsumption],
    ) -> dict[tuple[str, str], list[DailyConsumption]]:
        """Group daily consumption records by `(facility_id, medicine_id)` in date order."""
        indexed: dict[tuple[str, str], list[DailyConsumption]] = defaultdict(list)
        for rec in history:
            indexed[(rec.facility_id, rec.medicine_id)].append(rec)
        for pair_records in indexed.values():
            pair_records.sort(key=lambda r: r.date)
        return indexed

    def _precompute_baseline_analytics(self) -> None:
        """Precompute 30-day Holt forecasts and z-score anomalies once at startup."""
        for fac in self.dataset.facilities:
            for med in self.dataset.medicines:
                key = (fac.id, med.id)
                hist = self._consumption_by_pair.get(key, [])
                self._forecasts_cache[key] = forecast_demand(hist, horizon_days=30)
                self._anomalies_cache[key] = detect_anomalies(hist)

    def invalidate_caches(self) -> None:
        """Invalidate dynamic engine caches when inventory or transfer state changes."""
        self._stockouts_cache = None
        self._detail_cache.clear()
        self._expiry_cache = None
        self._procurement_cache = None
        self._risk_overview_cache = None

    def get_forecast(self, facility_id: str, medicine_id: str) -> DemandForecast | None:
        """Return precomputed 30-day Holt forecast for a facility-medicine pair."""
        return self._forecasts_cache.get((facility_id, medicine_id))

    def get_anomalies(self, facility_id: str, medicine_id: str) -> list[AnomalyPoint] | None:
        """Return precomputed anomaly points for a facility-medicine pair."""
        cached = self._anomalies_cache.get((facility_id, medicine_id))
        return list(cached) if cached is not None else None

    def get_cached_detail(
        self,
        facility_id: str,
        medicine_id: str,
    ) -> FacilityMedicinePrediction | None:
        """Return cached detail prediction if present."""
        return self._detail_cache.get((facility_id, medicine_id))

    def set_cached_detail(
        self,
        facility_id: str,
        medicine_id: str,
        detail: FacilityMedicinePrediction,
    ) -> None:
        """Store detail prediction in cache."""
        self._detail_cache[(facility_id, medicine_id)] = detail

    def list_facilities(self) -> list[Facility]:
        """Return all healthcare facilities."""
        return list(self.dataset.facilities)

    def get_facility(self, facility_id: str) -> Facility | None:
        """Return a single facility by ID, or None if not found."""
        return self._facility_by_id.get(facility_id)

    def list_medicines(self) -> list[Medicine]:
        """Return all tracked essential medicines."""
        return list(self.dataset.medicines)

    def get_medicine(self, medicine_id: str) -> Medicine | None:
        """Return a single medicine by ID, or None if not found."""
        return self._medicine_by_id.get(medicine_id)

    def get_inventory(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
    ) -> list[InventoryBatch]:
        """Return active inventory batches filtered by optional facility and medicine IDs."""
        batches = [b for b in self.dataset.batches if b.qty > 0]
        if facility_id:
            batches = [b for b in batches if b.facility_id == facility_id]
        if medicine_id:
            batches = [b for b in batches if b.medicine_id == medicine_id]
        return sorted(batches, key=lambda b: (b.days_to_expiry, b.batch_id))

    def get_in_transit_orders(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
    ) -> list[InTransitOrder]:
        """Return in-transit purchase orders and approved transfers."""
        orders = self.dataset.in_transit_orders
        if facility_id:
            orders = [o for o in orders if o.facility_id == facility_id]
        if medicine_id:
            orders = [o for o in orders if o.medicine_id == medicine_id]
        return list(orders)

    def get_consumption(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
        days: int | None = None,
    ) -> list[DailyConsumption]:
        """Return daily consumption records filtered by facility, medicine, and trailing days."""
        if facility_id and medicine_id:
            records = self._consumption_by_pair.get((facility_id, medicine_id), [])
            return list(records[-days:]) if days is not None else list(records)

        records = self.dataset.consumption_history
        if facility_id:
            records = [r for r in records if r.facility_id == facility_id]
        if medicine_id:
            records = [r for r in records if r.medicine_id == medicine_id]

        if days is not None and records:
            cutoff_dates = set(sorted({r.date for r in records})[-days:])
            records = [r for r in records if r.date in cutoff_dates]
        return list(records)

    def get_distance_matrix(self) -> list[FacilityDistance]:
        """Return the full pairwise haversine distance and transit-time matrix."""
        return list(self.dataset.distance_matrix)

    def get_transit_info(
        self,
        from_facility_id: str,
        to_facility_id: str,
    ) -> FacilityDistance | None:
        """Return distance and transit duration between two facilities."""
        return self._distance_by_pair.get((from_facility_id, to_facility_id))

    def list_proposals(
        self,
        status: ProposalStatus | None = None,
    ) -> list[RedistributionProposal]:
        """Return redistribution proposals optionally filtered by status."""
        if status is None:
            return list(self._proposals)
        return [p for p in self._proposals if p.status == status]

    def get_proposal(self, proposal_id: str) -> RedistributionProposal | None:
        """Return a redistribution proposal by ID, or None."""
        return next((p for p in self._proposals if p.id == proposal_id), None)

    def _locate_pending_proposal(self, proposal_id: str) -> tuple[int, RedistributionProposal]:
        """Look up a proposal by ID and assert it is still awaiting review."""
        idx = next((i for i, p in enumerate(self._proposals) if p.id == proposal_id), None)
        if idx is None:
            raise ProposalNotFoundError(f"Unknown proposal '{proposal_id}'.")
        proposal = self._proposals[idx]
        if proposal.status != "PENDING_APPROVAL":
            raise ProposalAlreadyReviewedError(f"Proposal '{proposal_id}' is already {proposal.status}.")
        return idx, proposal

    def _deduct_approved_batches(self, proposal: RedistributionProposal) -> None:
        """Deduct transferred units FEFO from the donor batches listed on `proposal`."""
        qty_remaining = proposal.qty
        batch_set = set(proposal.batch_ids)
        for b_idx, batch in enumerate(self.dataset.batches):
            if qty_remaining <= 0:
                break
            if batch.batch_id in batch_set and batch.facility_id == proposal.from_facility_id:
                taken = min(qty_remaining, batch.qty)
                self.dataset.batches[b_idx] = batch.model_copy(update={"qty": batch.qty - taken})
                qty_remaining -= taken

    def _append_transfer_in_transit(self, proposal: RedistributionProposal) -> None:
        """Add the approved inter-facility transfer to scheduled in-transit deliveries."""
        ref_date = self.dataset.reference_date
        self.dataset.in_transit_orders.append(
            InTransitOrder(
                po_id=f"XFER-{proposal.id}",
                facility_id=proposal.to_facility_id,
                medicine_id=proposal.medicine_id,
                qty=proposal.qty,
                order_date=ref_date,
                expected_arrival_date=ref_date + timedelta(days=proposal.transit_days),
                days_until_arrival=proposal.transit_days,
                supplier_name=f"Transfer from {proposal.from_facility_name}",
            )
        )

    def _finalize_proposal_review(
        self,
        *,
        idx: int,
        proposal: RedistributionProposal,
        new_status: ProposalStatus,
        action: Literal["APPROVED", "REJECTED"],
        decision: ProposalDecisionRequest,
        now: datetime,
    ) -> RedistributionProposal:
        """Persist updated proposal status, write audit log entry, and clear caches."""
        updated = proposal.model_copy(
            update={
                "status": new_status,
                "reviewed_by": decision.approver_name,
                "review_reason": decision.reason,
                "reviewed_at": now,
            }
        )
        self._proposals[idx] = updated
        verb = "Approved" if action == "APPROVED" else "Rejected"
        self._audit_log.append(
            AuditLogEntry(
                timestamp=now,
                proposal_id=proposal.id,
                action=action,
                approver_name=decision.approver_name,
                reason=decision.reason,
                details=(
                    f"{verb} {proposal.qty} units of {proposal.medicine_name} from "
                    f"{proposal.from_facility_id} to {proposal.to_facility_id}."
                ),
            )
        )
        self.invalidate_caches()
        return updated

    def approve_proposal(
        self,
        proposal_id: str,
        decision: ProposalDecisionRequest,
    ) -> RedistributionProposal:
        """Approve a proposal, update projected stock, invalidate caches, and log audit."""
        idx, proposal = self._locate_pending_proposal(proposal_id)
        now = datetime.now(timezone.utc)
        self._deduct_approved_batches(proposal)
        self._append_transfer_in_transit(proposal)
        return self._finalize_proposal_review(
            idx=idx, proposal=proposal, new_status="APPROVED",
            action="APPROVED", decision=decision, now=now,
        )

    def reject_proposal(
        self,
        proposal_id: str,
        decision: ProposalDecisionRequest,
    ) -> RedistributionProposal:
        """Reject a pending proposal, invalidate procurement cache, and record audit."""
        idx, proposal = self._locate_pending_proposal(proposal_id)
        now = datetime.now(timezone.utc)
        return self._finalize_proposal_review(
            idx=idx, proposal=proposal, new_status="REJECTED",
            action="REJECTED", decision=decision, now=now,
        )

    def get_audit_log(self) -> list[AuditLogEntry]:
        """Return the chronological in-memory audit log of proposal reviews."""
        return list(self._audit_log)


def initialize_store(seed: int = 42) -> SupplyStore:
    """Create, populate, and prewarm the in-memory SupplyStore deterministically."""
    dataset = generate_synthetic_dataset(seed=seed)
    return SupplyStore(seed=seed, dataset=dataset)
