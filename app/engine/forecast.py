"""Pure demand forecasting, stockout simulation, and anomaly detection engine."""

from __future__ import annotations

from datetime import date, timedelta
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from app.models import (
    AnomalyPoint,
    DailyConsumption,
    DemandForecast,
    FacilityMedicinePrediction,
    ForecastPoint,
    InTransitOrder,
    StockoutPrediction,
    StockoutStatus,
    WhatIfRequest,
    WhatIfResponse,
)

if TYPE_CHECKING:
    from app.data.store import SupplyStore

Z_80 = 1.28155
_ALPHA_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.7)
_BETA_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.2)


def compute_ewma_demand(quantities: Sequence[int], alpha: float = 0.25) -> float:
    """Compute exponentially weighted moving average daily demand."""
    if not quantities:
        return 0.0
    arr = np.asarray(quantities, dtype=float)
    ewma = float(arr[0])
    for value in arr[1:]:
        ewma = alpha * float(value) + (1.0 - alpha) * ewma
    return round(max(ewma, 0.0), 2)


def compute_days_of_cover(current_stock: int, avg_daily_demand: float) -> float:
    """Compute estimated days of cover from current stock and daily demand."""
    if avg_daily_demand <= 0:
        return 999.0
    return round(max(0, current_stock) / avg_daily_demand, 1)


def _estimate_weekday_indices(values: np.ndarray, weekdays: np.ndarray) -> np.ndarray:
    """Compute normalized multiplicative day-of-week seasonal indices with NumPy."""
    overall_mean = float(np.mean(values)) if len(values) > 0 else 0.0
    if overall_mean <= 0.0:
        return np.ones(7, dtype=float)

    counts = np.bincount(weekdays, minlength=7)
    sums = np.bincount(weekdays, weights=values, minlength=7)
    indices = np.ones(7, dtype=float)
    present = counts > 0
    indices[present] = np.clip((sums[present] / counts[present]) / overall_mean, 0.2, 3.0)

    norm_mean = float(np.mean(indices))
    if norm_mean > 0.0:
        indices = indices / norm_mean
    return indices


def _run_holt(
    deseasonalized: np.ndarray,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, float, float]:
    """Run Holt's linear exponential smoothing on a deseasonalized 1D series."""
    n = len(deseasonalized)
    fitted = np.zeros(n, dtype=float)
    if n == 0:
        return fitted, 0.0, 0.0

    level = float(deseasonalized[0])
    init_span = min(7, n - 1)
    raw_trend = (
        (float(deseasonalized[init_span]) - level) / init_span if init_span > 0 else 0.0
    )
    max_init_slope = 0.15 * max(level, 1.0)
    trend = max(-max_init_slope, min(max_init_slope, raw_trend))
    fitted[0] = max(0.0, level)

    one_minus_a = 1.0 - alpha
    one_minus_b = 1.0 - beta
    d_list = deseasonalized.tolist()

    for idx in range(1, n):
        pred = level + trend
        fitted[idx] = pred if pred > 0.0 else 0.0
        next_level = alpha * d_list[idx] + one_minus_a * pred
        next_trend = beta * (next_level - level) + one_minus_b * trend
        level = next_level
        trend = next_trend

    return fitted, level, trend


def forecast_demand(
    history: Sequence[DailyConsumption],
    horizon_days: int = 30,
) -> DemandForecast:
    """Forecast daily demand using Holt's linear smoothing and weekday seasonality."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")

    if not history:
        return DemandForecast(
            alpha=0.2,
            beta=0.05,
            residual_std=0.0,
            backtest_mape=0.0,
            avg_daily_forecast=0.0,
            daily_points=[],
        )

    ordered = sorted(history, key=lambda r: r.date)
    values = np.asarray([r.qty for r in ordered], dtype=float)
    weekdays = np.asarray([r.date.weekday() for r in ordered], dtype=int)
    last_date = ordered[-1].date

    if float(np.max(values)) <= 0.0:
        points = [
            ForecastPoint(
                date=last_date + timedelta(days=step),
                point_forecast=0.0,
                lower_80=0.0,
                upper_80=0.0,
            )
            for step in range(1, horizon_days + 1)
        ]
        return DemandForecast(
            alpha=0.2,
            beta=0.05,
            residual_std=0.0,
            backtest_mape=0.0,
            backtest_mae=0.0,
            backtest_wape=0.0,
            avg_daily_forecast=0.0,
            daily_points=points,
        )

    n = len(values)
    eval_len = min(28, max(1, n // 3)) if n >= 6 else n
    split_idx = max(1, n - eval_len) if n > eval_len else n

    train_seasonal = _estimate_weekday_indices(values[:split_idx], weekdays[:split_idx])
    seasonal_factors = train_seasonal[weekdays]
    deseason_eval = values / seasonal_factors
    eval_factors = seasonal_factors[n - eval_len :]
    actual_eval = values[n - eval_len :]

    best_alpha = 0.2
    best_beta = 0.05
    best_mae = float("inf")
    best_residuals = np.zeros(eval_len, dtype=float)
    best_preds = np.zeros(eval_len, dtype=float)

    for alpha in _ALPHA_GRID:
        for beta in _BETA_GRID:
            fitted_deseason, _, _ = _run_holt(deseason_eval, alpha, beta)
            preds_eval = np.maximum(0.0, fitted_deseason[n - eval_len :] * eval_factors)
            residuals = actual_eval - preds_eval
            mae = float(np.mean(np.abs(residuals)))
            if mae < best_mae:
                best_mae = mae
                best_alpha = alpha
                best_beta = beta
                best_residuals = residuals
                best_preds = preds_eval

    residual_std = round(float(np.std(best_residuals, ddof=0)), 3)
    nonzero_mask = actual_eval > 0.0
    if np.any(nonzero_mask):
        mape = float(
            np.mean(
                np.abs(actual_eval[nonzero_mask] - best_preds[nonzero_mask])
                / actual_eval[nonzero_mask]
            )
            * 100.0
        )
    else:
        mape = 0.0
    sum_actual = float(np.sum(actual_eval))
    wape = float(np.sum(np.abs(actual_eval - best_preds)) / sum_actual * 100.0) if sum_actual > 0.0 else 0.0

    # Vectorised forward projection
    full_seasonal = _estimate_weekday_indices(values, weekdays)
    full_deseason = values / full_seasonal[weekdays]
    _, final_level, final_trend = _run_holt(full_deseason, best_alpha, best_beta)

    steps = np.arange(1, horizon_days + 1, dtype=int)
    damping_sums = np.cumsum(0.92**steps)
    future_weekdays = (ordered[-1].date.weekday() + steps) % 7
    raw_points = np.maximum(
        0.0,
        (final_level + damping_sums * final_trend) * full_seasonal[future_weekdays],
    )
    half_widths = Z_80 * residual_std * np.sqrt(1.0 + 0.02 * (steps - 1))

    points_rounded = np.round(raw_points, 2)
    lowers_rounded = np.round(np.maximum(0.0, points_rounded - half_widths), 2)
    uppers_rounded = np.round(np.maximum(0.0, points_rounded + half_widths), 2)

    daily_points = [
        ForecastPoint(
            date=last_date + timedelta(days=int(step)),
            point_forecast=float(pt),
            lower_80=float(lo),
            upper_80=float(hi),
        )
        for step, pt, lo, hi in zip(
            steps.tolist(),
            points_rounded.tolist(),
            lowers_rounded.tolist(),
            uppers_rounded.tolist(),
        )
    ]

    avg_forecast = round(float(np.mean(points_rounded)), 2)
    return DemandForecast(
        alpha=best_alpha,
        beta=best_beta,
        residual_std=residual_std,
        backtest_mape=round(mape, 2),
        backtest_mae=round(best_mae, 2),
        backtest_wape=round(wape, 2),
        avg_daily_forecast=avg_forecast,
        daily_points=daily_points,
    )


def _normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function via math.erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _classify_status(days_to_stockout: int | None, lead_time_days: int) -> StockoutStatus:
    """Classify urgency: CRITICAL (<=7d or <= lead time), WARNING (<=14d), else OK."""
    if days_to_stockout is None:
        return "OK"
    if days_to_stockout <= 7 or days_to_stockout <= lead_time_days:
        return "CRITICAL"
    if days_to_stockout <= 14:
        return "WARNING"
    return "OK"


def predict_stockout(
    stock_on_hand: int,
    in_transit: Sequence[InTransitOrder],
    forecast: DemandForecast,
    lead_time_days: int = 5,
    facility_id: str = "",
    facility_name: str = "",
    medicine_id: str = "",
    medicine_name: str = "",
) -> StockoutPrediction:
    """Simulate day-by-day inventory depletion including scheduled in-transit arrivals."""
    points = forecast.daily_points
    total_in_transit = sum(o.qty for o in in_transit)

    if not points:
        status: StockoutStatus = "CRITICAL" if stock_on_hand <= 0 else "OK"
        return StockoutPrediction(
            facility_id=facility_id,
            facility_name=facility_name,
            medicine_id=medicine_id,
            medicine_name=medicine_name,
            stock_on_hand=stock_on_hand,
            in_transit_qty=total_in_transit,
            lead_time_days=lead_time_days,
            avg_daily_forecast=forecast.avg_daily_forecast,
            days_to_stockout=0 if stock_on_hand <= 0 else None,
            stockout_date=None,
            stockout_gap_days=0,
            probability_within_lead_time=1.0 if stock_on_hand <= 0 else 0.0,
            status=status,
            backtest_mape=forecast.backtest_mape,
            backtest_mae=forecast.backtest_mae,
            backtest_wape=forecast.backtest_wape,
        )

    first_forecast_date = points[0].date
    arrivals_by_date: dict[date, int] = {}
    early_arrivals = 0
    for order in in_transit:
        if order.expected_arrival_date < first_forecast_date:
            early_arrivals += order.qty
        else:
            arrivals_by_date[order.expected_arrival_date] = (
                arrivals_by_date.get(order.expected_arrival_date, 0) + order.qty
            )

    last_arrival_date = max(
        (arrival_dt for arrival_dt, qty in arrivals_by_date.items() if qty > 0),
        default=None,
    )

    running_stock = float(stock_on_hand + early_arrivals)
    days_to_stockout: int | None = None
    stockout_date: date | None = None
    stockout_gap_days = 0

    for day_idx, pt in enumerate(points, start=1):
        arrival_today = arrivals_by_date.get(pt.date, 0)
        if arrival_today > 0:
            running_stock = max(0.0, running_stock) + float(arrival_today)
        running_stock -= pt.point_forecast
        if running_stock <= 1e-9:
            if days_to_stockout is None:
                days_to_stockout = day_idx - 1 if running_stock < -1e-9 else day_idx
                stockout_date = pt.date
            if last_arrival_date is not None and pt.date < last_arrival_date:
                stockout_gap_days += 1
            running_stock = 0.0

    horizon_lt = min(max(1, lead_time_days), len(points))
    lt_points = points[:horizon_lt]
    cum_supply = float(stock_on_hand + early_arrivals)
    cum_mean = 0.0
    cum_var = 0.0
    prob_lt = 1.0 if cum_supply <= 0.0 and any(p.point_forecast > 0.0 for p in lt_points) else 0.0

    for pt in lt_points:
        cum_supply += float(arrivals_by_date.get(pt.date, 0))
        cum_mean += pt.point_forecast
        day_std = ((pt.upper_80 - pt.lower_80) / 2.0) / Z_80
        cum_var += day_std * day_std
        cum_std = math.sqrt(cum_var)

        if cum_supply <= 0.0:
            day_prob = 1.0 if cum_mean > 0.0 or forecast.avg_daily_forecast > 0.0 else 0.0
        elif cum_mean <= 0.0:
            day_prob = 0.0
        elif cum_std <= 1e-9:
            day_prob = 1.0 if cum_mean >= cum_supply - 1e-9 else 0.0
        else:
            z_score = (cum_supply - cum_mean) / cum_std
            day_prob = max(0.0, min(1.0, 1.0 - _normal_cdf(z_score)))
        if day_prob > prob_lt:
            prob_lt = day_prob

    status = _classify_status(days_to_stockout, lead_time_days)

    return StockoutPrediction(
        facility_id=facility_id,
        facility_name=facility_name,
        medicine_id=medicine_id,
        medicine_name=medicine_name,
        stock_on_hand=stock_on_hand,
        in_transit_qty=total_in_transit,
        lead_time_days=lead_time_days,
        avg_daily_forecast=forecast.avg_daily_forecast,
        days_to_stockout=days_to_stockout,
        stockout_date=stockout_date,
        stockout_gap_days=stockout_gap_days,
        probability_within_lead_time=round(prob_lt, 3),
        status=status,
        backtest_mape=forecast.backtest_mape,
        backtest_mae=forecast.backtest_mae,
        backtest_wape=forecast.backtest_wape,
    )


def detect_anomalies(
    history: Sequence[DailyConsumption],
    z_threshold: float = 3.0,
) -> list[AnomalyPoint]:
    """Flag days where consumption exceeds mean + z_threshold * std using NumPy."""
    if len(history) < 2:
        return []
    ordered = sorted(history, key=lambda r: r.date)
    qtys = np.asarray([r.qty for r in ordered], dtype=float)
    mean = float(np.mean(qtys))
    std = float(np.std(qtys, ddof=0))
    if std <= 1e-9:
        return []

    cutoff = mean + z_threshold * std
    flagged_indices = np.flatnonzero(qtys > cutoff)
    mean_r = round(mean, 2)
    std_r = round(std, 2)
    return [
        AnomalyPoint(
            date=ordered[int(idx)].date,
            qty=ordered[int(idx)].qty,
            mean=mean_r,
            std=std_r,
            z_score=round((float(qtys[int(idx)]) - mean) / std, 2),
        )
        for idx in flagged_indices.tolist()
    ]


def evaluate_facility_medicine(
    store: SupplyStore,
    facility_id: str,
    medicine_id: str,
    horizon_days: int = 30,
) -> FacilityMedicinePrediction:
    """Compute (or return cached) forecast, stockout projection, and anomalies for one pair."""
    if horizon_days == 30:
        cached = store.get_cached_detail(facility_id, medicine_id)
        if cached is not None:
            return cached

    facility = store.get_facility(facility_id)
    medicine = store.get_medicine(medicine_id)
    if facility is None or medicine is None:
        raise KeyError(f"Unknown facility '{facility_id}' or medicine '{medicine_id}'.")

    history = store.get_consumption(facility_id=facility_id, medicine_id=medicine_id)
    batches = store.get_inventory(facility_id=facility_id, medicine_id=medicine_id)
    in_transit = store.get_in_transit_orders(facility_id=facility_id, medicine_id=medicine_id)
    stock_on_hand = sum(b.qty for b in batches)

    forecast = (
        store.get_forecast(facility_id, medicine_id)
        if horizon_days == 30
        else forecast_demand(history, horizon_days=horizon_days)
    )
    if forecast is None:
        forecast = forecast_demand(history, horizon_days=horizon_days)

    stockout = predict_stockout(
        stock_on_hand=stock_on_hand,
        in_transit=in_transit,
        forecast=forecast,
        lead_time_days=medicine.lead_time_days,
        facility_id=facility.id,
        facility_name=facility.name,
        medicine_id=medicine.id,
        medicine_name=medicine.name,
    )
    anomalies = store.get_anomalies(facility_id, medicine_id)
    if anomalies is None:
        anomalies = detect_anomalies(history)

    detail = FacilityMedicinePrediction(
        facility=facility,
        medicine=medicine,
        stock_on_hand=stock_on_hand,
        in_transit_orders=in_transit,
        history=history,
        forecast=forecast,
        stockout=stockout,
        anomalies=anomalies,
    )
    if horizon_days == 30:
        store.set_cached_detail(facility_id, medicine_id, detail)
    return detail


def evaluate_all_stockouts(
    store: SupplyStore,
    horizon_days: int = 30,
) -> list[StockoutPrediction]:
    """Evaluate stockout predictions across all facility×medicine pairs sorted by urgency."""
    if horizon_days == 30 and store._stockouts_cache is not None:
        return list(store._stockouts_cache)

    predictions: list[StockoutPrediction] = []
    for facility in store.list_facilities():
        for medicine in store.list_medicines():
            detail = evaluate_facility_medicine(
                store=store,
                facility_id=facility.id,
                medicine_id=medicine.id,
                horizon_days=horizon_days,
            )
            predictions.append(detail.stockout)

    urgency_rank: dict[StockoutStatus, int] = {"CRITICAL": 0, "WARNING": 1, "OK": 2}
    predictions.sort(
        key=lambda p: (
            urgency_rank[p.status],
            p.days_to_stockout if p.days_to_stockout is not None else 9999,
            -p.probability_within_lead_time,
        )
    )
    if horizon_days == 30:
        store._stockouts_cache = list(predictions)
    return predictions


def _scale_forecast(forecast: DemandForecast, demand_change_pct: float) -> DemandForecast:
    """Scale a DemandForecast's daily points and std dev by a percentage change."""
    factor = max(0.0, 1.0 + demand_change_pct / 100.0)
    if abs(factor - 1.0) <= 1e-9:
        return forecast

    scaled_points = [
        ForecastPoint(
            date=pt.date,
            point_forecast=round(pt.point_forecast * factor, 2),
            lower_80=round(pt.lower_80 * factor, 2),
            upper_80=round(pt.upper_80 * factor, 2),
        )
        for pt in forecast.daily_points
    ]
    return DemandForecast(
        alpha=forecast.alpha,
        beta=forecast.beta,
        residual_std=round(forecast.residual_std * factor, 3),
        backtest_mape=forecast.backtest_mape,
        avg_daily_forecast=round(forecast.avg_daily_forecast * factor, 2),
        daily_points=scaled_points,
    )


class _ScenarioStoreView:
    """Lightweight read-only view over SupplyStore with isolated scenario overrides."""

    def __init__(
        self,
        base_store: SupplyStore,
        *,
        target_facility_id: str,
        target_medicine_id: str,
        scaled_forecast: DemandForecast,
        supplier_delay_days: int,
    ) -> None:
        self._base = base_store
        self._target_fid = target_facility_id
        self._target_mid = target_medicine_id
        self._scaled_forecast = scaled_forecast
        self._delay_days = supplier_delay_days
        self.dataset = base_store.dataset

        self._meds = [
            (
                m.model_copy(update={"lead_time_days": min(60, m.lead_time_days + supplier_delay_days)})
                if m.id == target_medicine_id and supplier_delay_days > 0
                else m
            )
            for m in base_store.list_medicines()
        ]
        self._med_by_id = {m.id: m for m in self._meds}
        self._proposals: list = []

    def list_facilities(self):
        return self._base.list_facilities()

    def get_facility(self, facility_id: str):
        return self._base.get_facility(facility_id)

    def list_medicines(self):
        return list(self._meds)

    def get_medicine(self, medicine_id: str):
        return self._med_by_id.get(medicine_id)

    def get_inventory(self, facility_id: str | None = None, medicine_id: str | None = None):
        return self._base.get_inventory(facility_id=facility_id, medicine_id=medicine_id)

    def get_in_transit_orders(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
    ):
        orders = self._base.get_in_transit_orders(facility_id=facility_id, medicine_id=medicine_id)
        if self._delay_days <= 0:
            return orders
        shifted = []
        for o in orders:
            if (
                o.medicine_id == self._target_mid
                and not o.po_id.startswith("XFER-")
            ):
                shifted.append(
                    o.model_copy(
                        update={
                            "expected_arrival_date": o.expected_arrival_date + timedelta(days=self._delay_days),
                            "days_until_arrival": o.days_until_arrival + self._delay_days,
                        }
                    )
                )
            else:
                shifted.append(o)
        return shifted

    def get_consumption(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
        days: int | None = None,
    ):
        return self._base.get_consumption(facility_id=facility_id, medicine_id=medicine_id, days=days)

    def get_transit_info(self, from_facility_id: str, to_facility_id: str):
        return self._base.get_transit_info(from_facility_id, to_facility_id)

    def get_forecast(self, facility_id: str, medicine_id: str) -> DemandForecast | None:
        if facility_id == self._target_fid and medicine_id == self._target_mid:
            return self._scaled_forecast
        return self._base.get_forecast(facility_id, medicine_id)

    def list_proposals(self, status: str | None = None):
        if status is None:
            return list(self._proposals)
        return [p for p in self._proposals if p.status == status]


def simulate_what_if(store: SupplyStore, request: WhatIfRequest) -> WhatIfResponse:
    """Recompute stockout, redistribution, and procurement under a non-mutating scenario."""
    from app.engine.procurement import evaluate_procurement_recommendations
    from app.engine.redistribution import generate_redistribution_proposals

    fac = store.get_facility(request.facility_id)
    med = store.get_medicine(request.medicine_id)
    if fac is None or med is None:
        raise KeyError(f"Unknown facility '{request.facility_id}' or medicine '{request.medicine_id}'.")

    # Baseline metrics
    baseline_detail = evaluate_facility_medicine(store, fac.id, med.id)
    baseline_stockout = baseline_detail.stockout
    baseline_med_proposals = [
        p
        for p in store.list_proposals(status="PENDING_APPROVAL")
        if p.medicine_id == med.id
    ]
    baseline_proc_all = evaluate_procurement_recommendations(store)
    baseline_proc = next(
        (
            r
            for r in baseline_proc_all.recommendations
            if r.facility_id == fac.id and r.medicine_id == med.id
        ),
        None,
    )

    # Simulated scenario view (never mutates `store`)
    sim_forecast = _scale_forecast(baseline_detail.forecast, request.demand_change_pct)
    sim_view = _ScenarioStoreView(
        store,
        target_facility_id=fac.id,
        target_medicine_id=med.id,
        scaled_forecast=sim_forecast,
        supplier_delay_days=request.supplier_delay_days,
    )
    sim_view._procurement_cache = None

    sim_med = sim_view.get_medicine(med.id) or med
    sim_in_transit = sim_view.get_in_transit_orders(facility_id=fac.id, medicine_id=med.id)
    sim_stockout = predict_stockout(
        stock_on_hand=baseline_detail.stock_on_hand,
        in_transit=sim_in_transit,
        forecast=sim_forecast,
        lead_time_days=sim_med.lead_time_days,
        facility_id=fac.id,
        facility_name=fac.name,
        medicine_id=med.id,
        medicine_name=med.name,
    )

    sim_all_proposals = generate_redistribution_proposals(sim_view)  # type: ignore[arg-type]
    sim_view._proposals = sim_all_proposals
    sim_med_proposals = [p for p in sim_all_proposals if p.medicine_id == med.id]

    sim_proc_all = evaluate_procurement_recommendations(sim_view)  # type: ignore[arg-type]
    sim_proc = next(
        (
            r
            for r in sim_proc_all.recommendations
            if r.facility_id == fac.id and r.medicine_id == med.id
        ),
        None,
    )

    # Compute structured diffs
    days_delta = (
        (sim_stockout.days_to_stockout - baseline_stockout.days_to_stockout)
        if sim_stockout.days_to_stockout is not None
        and baseline_stockout.days_to_stockout is not None
        else None
    )
    prob_delta = round(
        sim_stockout.probability_within_lead_time - baseline_stockout.probability_within_lead_time,
        3,
    )

    base_xfer_qty = sum(
        p.qty
        for p in baseline_med_proposals
        if p.to_facility_id == fac.id or p.from_facility_id == fac.id
    )
    sim_xfer_qty = sum(
        p.qty
        for p in sim_med_proposals
        if p.to_facility_id == fac.id or p.from_facility_id == fac.id
    )

    base_routes = {
        (p.from_facility_id, p.to_facility_id): p.qty for p in baseline_med_proposals
    }
    sim_routes = {
        (p.from_facility_id, p.to_facility_id): p.qty for p in sim_med_proposals
    }
    diff_summary: list[str] = []
    for route in sorted(set(base_routes) | set(sim_routes)):
        b_q = base_routes.get(route, 0)
        s_q = sim_routes.get(route, 0)
        if b_q == 0 and s_q > 0:
            diff_summary.append(f"Added transfer {route[0]} -> {route[1]}: {s_q} {med.unit}.")
        elif b_q > 0 and s_q == 0:
            diff_summary.append(f"Removed transfer {route[0]} -> {route[1]} (was {b_q} {med.unit}).")
        elif b_q != s_q:
            diff_summary.append(
                f"Adjusted transfer {route[0]} -> {route[1]}: {b_q} -> {s_q} {med.unit}."
            )
    if not diff_summary:
        diff_summary.append("No change in inter-facility transfer plan for this medicine.")

    base_order_qty = baseline_proc.order_qty if baseline_proc else 0
    sim_order_qty = sim_proc.order_qty if sim_proc else 0
    base_cost = baseline_proc.estimated_cost if baseline_proc else 0.0
    sim_cost = sim_proc.estimated_cost if sim_proc else 0.0

    return WhatIfResponse(
        facility_id=fac.id,
        facility_name=fac.name,
        medicine_id=med.id,
        medicine_name=med.name,
        demand_change_pct=request.demand_change_pct,
        supplier_delay_days=request.supplier_delay_days,
        baseline_stockout=baseline_stockout,
        simulated_stockout=sim_stockout,
        days_to_stockout_delta=days_delta,
        probability_delta=prob_delta,
        status_changed=sim_stockout.status != baseline_stockout.status,
        baseline_transfers_count=len(baseline_med_proposals),
        simulated_transfers_count=len(sim_med_proposals),
        baseline_transfer_qty=base_xfer_qty,
        simulated_transfer_qty=sim_xfer_qty,
        transfer_diff_summary=diff_summary,
        simulated_proposals=sim_med_proposals,
        baseline_order_qty=base_order_qty,
        simulated_order_qty=sim_order_qty,
        order_qty_delta=sim_order_qty - base_order_qty,
        baseline_estimated_cost=base_cost,
        simulated_estimated_cost=sim_cost,
        cost_delta=round(sim_cost - base_cost, 2),
        simulated_procurement=sim_proc,
    )
