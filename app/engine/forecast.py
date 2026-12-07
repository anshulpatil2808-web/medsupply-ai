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
    Facility,
    FacilityDistance,
    FacilityMedicinePrediction,
    ForecastPoint,
    InTransitOrder,
    InventoryBatch,
    Medicine,
    ProcurementRecommendation,
    RedistributionProposal,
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
    return indices / norm_mean if norm_mean > 0.0 else indices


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
    raw_trend = (float(deseasonalized[init_span]) - level) / init_span if init_span > 0 else 0.0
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
        trend = beta * (next_level - level) + one_minus_b * trend
        level = next_level
    return fitted, level, trend


def _build_zero_forecast(last_date: date | None, horizon_days: int) -> DemandForecast:
    """Return a zeroed forecast when history is empty or all recorded demand is zero."""
    points = (
        [
            ForecastPoint(
                date=last_date + timedelta(days=step),
                point_forecast=0.0,
                lower_80=0.0,
                upper_80=0.0,
            )
            for step in range(1, horizon_days + 1)
        ]
        if last_date is not None
        else []
    )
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


def _tune_holt_parameters(
    values: np.ndarray,
    weekdays: np.ndarray,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Grid-search Holt smoothing parameters against trailing backtest MAE."""
    n = len(values)
    eval_len = min(28, max(1, n // 3)) if n >= 6 else n
    split_idx = max(1, n - eval_len) if n > eval_len else n

    train_seasonal = _estimate_weekday_indices(values[:split_idx], weekdays[:split_idx])
    seasonal_factors = train_seasonal[weekdays]
    deseason_eval = values / seasonal_factors
    eval_factors = seasonal_factors[n - eval_len :]
    actual_eval = values[n - eval_len :]

    best_alpha, best_beta, best_mae = 0.2, 0.05, float("inf")
    best_residuals = np.zeros(eval_len, dtype=float)
    best_preds = np.zeros(eval_len, dtype=float)
    for alpha in _ALPHA_GRID:
        for beta in _BETA_GRID:
            fitted_deseason, _, _ = _run_holt(deseason_eval, alpha, beta)
            preds_eval = np.maximum(0.0, fitted_deseason[n - eval_len :] * eval_factors)
            residuals = actual_eval - preds_eval
            mae = float(np.mean(np.abs(residuals)))
            if mae < best_mae:
                best_alpha, best_beta, best_mae = alpha, beta, mae
                best_residuals, best_preds = residuals, preds_eval
    return best_alpha, best_beta, best_mae, best_residuals, best_preds


def _compute_backtest_rates(actual_eval: np.ndarray, best_preds: np.ndarray) -> tuple[float, float]:
    """Compute backtest MAPE and WAPE percentages over the evaluation window."""
    nonzero_mask = actual_eval > 0.0
    mape = (
        float(np.mean(np.abs(actual_eval[nonzero_mask] - best_preds[nonzero_mask]) / actual_eval[nonzero_mask]) * 100.0)
        if np.any(nonzero_mask)
        else 0.0
    )
    sum_actual = float(np.sum(actual_eval))
    wape = float(np.sum(np.abs(actual_eval - best_preds)) / sum_actual * 100.0) if sum_actual > 0.0 else 0.0
    return mape, wape


def _project_future_points(
    values: np.ndarray,
    weekdays: np.ndarray,
    last_date: date,
    horizon_days: int,
    alpha: float,
    beta: float,
    residual_std: float,
) -> list[ForecastPoint]:
    """Project seasonal damped-trend daily forecast points with 80% confidence bands."""
    full_seasonal = _estimate_weekday_indices(values, weekdays)
    _, final_level, final_trend = _run_holt(values / full_seasonal[weekdays], alpha, beta)

    steps = np.arange(1, horizon_days + 1, dtype=int)
    damping_sums = np.cumsum(0.92**steps)
    future_weekdays = (last_date.weekday() + steps) % 7
    raw_points = np.maximum(0.0, (final_level + damping_sums * final_trend) * full_seasonal[future_weekdays])
    half_widths = Z_80 * residual_std * np.sqrt(1.0 + 0.02 * (steps - 1))

    points_r = np.round(raw_points, 2)
    lowers_r = np.round(np.maximum(0.0, points_r - half_widths), 2)
    uppers_r = np.round(np.maximum(0.0, points_r + half_widths), 2)
    return [
        ForecastPoint(
            date=last_date + timedelta(days=int(step)),
            point_forecast=float(pt),
            lower_80=float(lo),
            upper_80=float(hi),
        )
        for step, pt, lo, hi in zip(steps.tolist(), points_r.tolist(), lowers_r.tolist(), uppers_r.tolist())
    ]


def forecast_demand(
    history: Sequence[DailyConsumption],
    horizon_days: int = 30,
) -> DemandForecast:
    """Forecast daily demand using Holt's linear smoothing and weekday seasonality."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    if not history:
        return _build_zero_forecast(None, horizon_days)

    ordered = sorted(history, key=lambda r: r.date)
    values = np.asarray([r.qty for r in ordered], dtype=float)
    weekdays = np.asarray([r.date.weekday() for r in ordered], dtype=int)
    last_date = ordered[-1].date
    if float(np.max(values)) <= 0.0:
        return _build_zero_forecast(last_date, horizon_days)

    alpha, beta, best_mae, residuals, preds = _tune_holt_parameters(values, weekdays)
    residual_std = round(float(np.std(residuals, ddof=0)), 3)
    eval_len = len(preds)
    mape, wape = _compute_backtest_rates(values[len(values) - eval_len :], preds)
    daily_points = _project_future_points(values, weekdays, last_date, horizon_days, alpha, beta, residual_std)
    avg_forecast = round(sum(pt.point_forecast for pt in daily_points) / len(daily_points), 2)
    return DemandForecast(
        alpha=alpha,
        beta=beta,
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


def _build_empty_forecast_stockout(
    stock_on_hand: int,
    total_in_transit: int,
    forecast: DemandForecast,
    lead_time_days: int,
    facility_id: str,
    facility_name: str,
    medicine_id: str,
    medicine_name: str,
) -> StockoutPrediction:
    """Build stockout prediction when forecast has no daily points."""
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


def _partition_in_transit(
    in_transit: Sequence[InTransitOrder],
    first_forecast_date: date,
) -> tuple[dict[date, int], int, date | None]:
    """Group in-transit quantities by arrival date and aggregate pre-horizon arrivals."""
    arrivals_by_date: dict[date, int] = {}
    early_arrivals = 0
    for order in in_transit:
        if order.expected_arrival_date < first_forecast_date:
            early_arrivals += order.qty
        else:
            arrivals_by_date[order.expected_arrival_date] = (
                arrivals_by_date.get(order.expected_arrival_date, 0) + order.qty
            )
    last_arrival_date = max((dt for dt, qty in arrivals_by_date.items() if qty > 0), default=None)
    return arrivals_by_date, early_arrivals, last_arrival_date


def _simulate_daily_depletion(
    points: Sequence[ForecastPoint],
    arrivals_by_date: dict[date, int],
    starting_stock: float,
    last_arrival_date: date | None,
) -> tuple[int | None, date | None, int]:
    """Simulate day-by-day inventory depletion across the forecast horizon."""
    running_stock = starting_stock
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
    return days_to_stockout, stockout_date, stockout_gap_days


def _compute_lead_time_probability(
    points: Sequence[ForecastPoint],
    arrivals_by_date: dict[date, int],
    starting_stock: float,
    lead_time_days: int,
    avg_daily_forecast: float,
) -> float:
    """Compute cumulative stockout probability across the supplier lead-time window."""
    lt_points = points[: min(max(1, lead_time_days), len(points))]
    cum_supply = starting_stock
    cum_mean, cum_var = 0.0, 0.0
    prob_lt = 1.0 if cum_supply <= 0.0 and any(p.point_forecast > 0.0 for p in lt_points) else 0.0

    for pt in lt_points:
        cum_supply += float(arrivals_by_date.get(pt.date, 0))
        cum_mean += pt.point_forecast
        day_std = ((pt.upper_80 - pt.lower_80) / 2.0) / Z_80
        cum_var += day_std * day_std
        cum_std = math.sqrt(cum_var)

        if cum_supply <= 0.0:
            day_prob = 1.0 if cum_mean > 0.0 or avg_daily_forecast > 0.0 else 0.0
        elif cum_mean <= 0.0:
            day_prob = 0.0
        elif cum_std <= 1e-9:
            day_prob = 1.0 if cum_mean >= cum_supply - 1e-9 else 0.0
        else:
            day_prob = max(0.0, min(1.0, 1.0 - _normal_cdf((cum_supply - cum_mean) / cum_std)))
        prob_lt = max(prob_lt, day_prob)
    return round(prob_lt, 3)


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
        return _build_empty_forecast_stockout(
            stock_on_hand, total_in_transit, forecast, lead_time_days,
            facility_id, facility_name, medicine_id, medicine_name,
        )

    arrivals_by_date, early_arrivals, last_arrival_date = _partition_in_transit(in_transit, points[0].date)
    starting_stock = float(stock_on_hand + early_arrivals)
    days_to_stockout, stockout_date, gap_days = _simulate_daily_depletion(
        points, arrivals_by_date, starting_stock, last_arrival_date,
    )
    prob_lt = _compute_lead_time_probability(
        points, arrivals_by_date, starting_stock, lead_time_days, forecast.avg_daily_forecast,
    )
    return StockoutPrediction(
        facility_id=facility_id, facility_name=facility_name,
        medicine_id=medicine_id, medicine_name=medicine_name,
        stock_on_hand=stock_on_hand, in_transit_qty=total_in_transit,
        lead_time_days=lead_time_days, avg_daily_forecast=forecast.avg_daily_forecast,
        days_to_stockout=days_to_stockout, stockout_date=stockout_date, stockout_gap_days=gap_days,
        probability_within_lead_time=prob_lt, status=_classify_status(days_to_stockout, lead_time_days),
        backtest_mape=forecast.backtest_mape, backtest_mae=forecast.backtest_mae, backtest_wape=forecast.backtest_wape,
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
    mean_r, std_r = round(mean, 2), round(std, 2)
    return [
        AnomalyPoint(
            date=ordered[int(idx)].date,
            qty=ordered[int(idx)].qty,
            mean=mean_r,
            std=std_r,
            z_score=round((float(qtys[int(idx)]) - mean) / std, 2),
        )
        for idx in np.flatnonzero(qtys > cutoff).tolist()
    ]


def _resolve_pair_entities(store: SupplyStore, facility_id: str, medicine_id: str) -> tuple[Facility, Medicine]:
    """Look up facility and medicine objects or raise KeyError when missing."""
    facility = store.get_facility(facility_id)
    medicine = store.get_medicine(medicine_id)
    if facility is None or medicine is None:
        raise KeyError(f"Unknown facility '{facility_id}' or medicine '{medicine_id}'.")
    return facility, medicine


def evaluate_facility_medicine(
    store: SupplyStore,
    facility_id: str,
    medicine_id: str,
    horizon_days: int = 30,
) -> FacilityMedicinePrediction:
    """Compute (or return cached) forecast, stockout projection, and anomalies for one pair."""
    if horizon_days == 30 and (cached := store.get_cached_detail(facility_id, medicine_id)) is not None:
        return cached

    facility, medicine = _resolve_pair_entities(store, facility_id, medicine_id)
    history = store.get_consumption(facility_id=facility_id, medicine_id=medicine_id)
    batches = store.get_inventory(facility_id=facility_id, medicine_id=medicine_id)
    in_transit = store.get_in_transit_orders(facility_id=facility_id, medicine_id=medicine_id)
    stock_on_hand = sum(b.qty for b in batches)

    forecast = store.get_forecast(facility_id, medicine_id) if horizon_days == 30 else None
    if forecast is None:
        forecast = forecast_demand(history, horizon_days=horizon_days)

    stockout = predict_stockout(
        stock_on_hand=stock_on_hand, in_transit=in_transit, forecast=forecast,
        lead_time_days=medicine.lead_time_days, facility_id=facility.id, facility_name=facility.name,
        medicine_id=medicine.id, medicine_name=medicine.name,
    )
    anomalies = (store.get_anomalies(facility_id, medicine_id) if horizon_days == 30 else None)
    if anomalies is None:
        anomalies = detect_anomalies(history)

    detail = FacilityMedicinePrediction(
        facility=facility, medicine=medicine, stock_on_hand=stock_on_hand,
        in_transit_orders=in_transit, history=history, forecast=forecast,
        stockout=stockout, anomalies=anomalies,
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

    predictions = [
        evaluate_facility_medicine(
            store=store, facility_id=facility.id, medicine_id=medicine.id, horizon_days=horizon_days,
        ).stockout
        for facility in store.list_facilities()
        for medicine in store.list_medicines()
    ]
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
        """Initialize a non-mutating scenario view with overridden forecast and lead times."""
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
        self._proposals: list[RedistributionProposal] = []
        self._procurement_cache: object | None = None

    def list_facilities(self) -> list[Facility]:
        """Return all facilities from the underlying store."""
        return self._base.list_facilities()

    def get_facility(self, facility_id: str) -> Facility | None:
        """Return a facility by ID from the underlying store."""
        return self._base.get_facility(facility_id)

    def list_medicines(self) -> list[Medicine]:
        """Return medicines with scenario-adjusted lead times."""
        return list(self._meds)

    def get_medicine(self, medicine_id: str) -> Medicine | None:
        """Return a medicine with scenario-adjusted lead time if present."""
        return self._med_by_id.get(medicine_id)

    def get_inventory(self, facility_id: str | None = None, medicine_id: str | None = None) -> list[InventoryBatch]:
        """Return inventory batches from the underlying store."""
        return self._base.get_inventory(facility_id=facility_id, medicine_id=medicine_id)

    def get_in_transit_orders(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
    ) -> list[InTransitOrder]:
        """Return in-transit orders with supplier delay applied to target POs."""
        orders = self._base.get_in_transit_orders(facility_id=facility_id, medicine_id=medicine_id)
        if self._delay_days <= 0:
            return orders
        return [
            o.model_copy(
                update={
                    "expected_arrival_date": o.expected_arrival_date + timedelta(days=self._delay_days),
                    "days_until_arrival": o.days_until_arrival + self._delay_days,
                }
            )
            if o.medicine_id == self._target_mid and not o.po_id.startswith("XFER-")
            else o
            for o in orders
        ]

    def get_consumption(
        self,
        facility_id: str | None = None,
        medicine_id: str | None = None,
        days: int | None = None,
    ) -> list[DailyConsumption]:
        """Return consumption history from the underlying store."""
        return self._base.get_consumption(facility_id=facility_id, medicine_id=medicine_id, days=days)

    def get_transit_info(self, from_facility_id: str, to_facility_id: str) -> FacilityDistance | None:
        """Return facility distance metadata from the underlying store."""
        return self._base.get_transit_info(from_facility_id, to_facility_id)

    def get_forecast(self, facility_id: str, medicine_id: str) -> DemandForecast | None:
        """Return the scaled scenario forecast for the target pair or base forecast otherwise."""
        if facility_id == self._target_fid and medicine_id == self._target_mid:
            return self._scaled_forecast
        return self._base.get_forecast(facility_id, medicine_id)

    def list_proposals(self, status: str | None = None) -> list[RedistributionProposal]:
        """Return simulated redistribution proposals optionally filtered by status."""
        if status is None:
            return list(self._proposals)
        return [p for p in self._proposals if p.status == status]


def _collect_pair_baseline(
    store: SupplyStore,
    fac_id: str,
    med_id: str,
) -> tuple[FacilityMedicinePrediction, list[RedistributionProposal], ProcurementRecommendation | None]:
    """Fetch baseline stockout detail, active proposals, and procurement recommendation."""
    from app.engine.procurement import evaluate_procurement_recommendations

    baseline_detail = evaluate_facility_medicine(store, fac_id, med_id)
    baseline_proposals = [p for p in store.list_proposals(status="PENDING_APPROVAL") if p.medicine_id == med_id]
    baseline_proc = next(
        (r for r in evaluate_procurement_recommendations(store).recommendations if r.facility_id == fac_id and r.medicine_id == med_id),
        None,
    )
    return baseline_detail, baseline_proposals, baseline_proc


def _run_scenario_engines(
    store: SupplyStore,
    fac: Facility,
    med: Medicine,
    baseline_detail: FacilityMedicinePrediction,
    request: WhatIfRequest,
) -> tuple[StockoutPrediction, list[RedistributionProposal], ProcurementRecommendation | None]:
    """Run stockout, redistribution, and procurement models inside an isolated scenario view."""
    from app.engine.procurement import evaluate_procurement_recommendations
    from app.engine.redistribution import generate_redistribution_proposals

    sim_forecast = _scale_forecast(baseline_detail.forecast, request.demand_change_pct)
    sim_view = _ScenarioStoreView(
        store, target_facility_id=fac.id, target_medicine_id=med.id,
        scaled_forecast=sim_forecast, supplier_delay_days=request.supplier_delay_days,
    )
    sim_med = sim_view.get_medicine(med.id) or med
    sim_stockout = predict_stockout(
        stock_on_hand=baseline_detail.stock_on_hand,
        in_transit=sim_view.get_in_transit_orders(facility_id=fac.id, medicine_id=med.id),
        forecast=sim_forecast, lead_time_days=sim_med.lead_time_days,
        facility_id=fac.id, facility_name=fac.name, medicine_id=med.id, medicine_name=med.name,
    )
    sim_all_proposals = generate_redistribution_proposals(sim_view)  # type: ignore[arg-type]
    sim_view._proposals = sim_all_proposals
    sim_med_proposals = [p for p in sim_all_proposals if p.medicine_id == med.id]
    sim_proc = next(
        (r for r in evaluate_procurement_recommendations(sim_view).recommendations if r.facility_id == fac.id and r.medicine_id == med.id),  # type: ignore[arg-type]
        None,
    )
    return sim_stockout, sim_med_proposals, sim_proc


def _summarize_transfer_diffs(
    baseline_proposals: list[RedistributionProposal],
    sim_proposals: list[RedistributionProposal],
    unit: str,
) -> list[str]:
    """Produce human-readable transfer quantity deltas between baseline and scenario plans."""
    base_routes = {(p.from_facility_id, p.to_facility_id): p.qty for p in baseline_proposals}
    sim_routes = {(p.from_facility_id, p.to_facility_id): p.qty for p in sim_proposals}
    diff_summary: list[str] = []
    for route in sorted(set(base_routes) | set(sim_routes)):
        b_q, s_q = base_routes.get(route, 0), sim_routes.get(route, 0)
        if b_q == 0 and s_q > 0:
            diff_summary.append(f"Added transfer {route[0]} -> {route[1]}: {s_q} {unit}.")
        elif b_q > 0 and s_q == 0:
            diff_summary.append(f"Removed transfer {route[0]} -> {route[1]} (was {b_q} {unit}).")
        elif b_q != s_q:
            diff_summary.append(f"Adjusted transfer {route[0]} -> {route[1]}: {b_q} -> {s_q} {unit}.")
    return diff_summary or ["No change in inter-facility transfer plan for this medicine."]


def _sum_pair_transfer_qty(props: list[RedistributionProposal], fac_id: str) -> int:
    """Sum transfer units involving `fac_id` either as donor or recipient."""
    return sum(p.qty for p in props if p.to_facility_id == fac_id or p.from_facility_id == fac_id)


def simulate_what_if(store: SupplyStore, request: WhatIfRequest) -> WhatIfResponse:
    """Recompute stockout, redistribution, and procurement under a non-mutating scenario."""
    fac, med = _resolve_pair_entities(store, request.facility_id, request.medicine_id)
    baseline_detail, base_props, base_proc = _collect_pair_baseline(store, fac.id, med.id)
    sim_stockout, sim_props, sim_proc = _run_scenario_engines(store, fac, med, baseline_detail, request)
    base_so = baseline_detail.stockout

    days_delta = (
        (sim_stockout.days_to_stockout - base_so.days_to_stockout)
        if sim_stockout.days_to_stockout is not None and base_so.days_to_stockout is not None
        else None
    )
    base_order = base_proc.order_qty if base_proc else 0
    sim_order = sim_proc.order_qty if sim_proc else 0
    base_cost = base_proc.estimated_cost if base_proc else 0.0
    sim_cost = sim_proc.estimated_cost if sim_proc else 0.0

    return WhatIfResponse(
        facility_id=fac.id, facility_name=fac.name, medicine_id=med.id, medicine_name=med.name,
        demand_change_pct=request.demand_change_pct, supplier_delay_days=request.supplier_delay_days,
        baseline_stockout=base_so, simulated_stockout=sim_stockout, days_to_stockout_delta=days_delta,
        probability_delta=round(sim_stockout.probability_within_lead_time - base_so.probability_within_lead_time, 3),
        status_changed=sim_stockout.status != base_so.status,
        baseline_transfers_count=len(base_props), simulated_transfers_count=len(sim_props),
        baseline_transfer_qty=_sum_pair_transfer_qty(base_props, fac.id),
        simulated_transfer_qty=_sum_pair_transfer_qty(sim_props, fac.id),
        transfer_diff_summary=_summarize_transfer_diffs(base_props, sim_props, med.unit),
        simulated_proposals=sim_props, baseline_order_qty=base_order, simulated_order_qty=sim_order,
        order_qty_delta=sim_order - base_order, baseline_estimated_cost=base_cost,
        simulated_estimated_cost=sim_cost, cost_delta=round(sim_cost - base_cost, 2),
        simulated_procurement=sim_proc,
    )
