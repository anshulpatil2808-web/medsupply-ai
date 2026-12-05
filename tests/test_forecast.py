"""Unit and integration tests for demand forecasting, stockouts, and anomalies."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

from app.config import Settings
from app.data.store import initialize_store
from app.engine.forecast import (
    detect_anomalies,
    evaluate_all_stockouts,
    evaluate_facility_medicine,
    forecast_demand,
    predict_stockout,
)
from app.main import create_app
from app.models import DailyConsumption, InTransitOrder


def _build_series(quantities: list[int], start: date = date(2026, 6, 1)) -> list[DailyConsumption]:
    """Build a synthetic DailyConsumption sequence for unit tests."""
    return [
        DailyConsumption(
            date=start + timedelta(days=i),
            facility_id="FAC-TEST",
            medicine_id="MED-TEST",
            qty=q,
        )
        for i, q in enumerate(quantities)
    ]


def test_constant_demand_gives_exact_days_to_stockout() -> None:
    """Constant daily demand produces zero MAPE and exact integer days_to_stockout."""
    history = _build_series([10] * 60)
    forecast = forecast_demand(history, horizon_days=30)

    assert forecast.backtest_mape == 0.0
    assert forecast.residual_std == 0.0
    assert forecast.daily_points[0].point_forecast == 10.0
    assert forecast.daily_points[0].lower_80 == 10.0
    assert forecast.daily_points[0].upper_80 == 10.0

    pred = predict_stockout(stock_on_hand=50, in_transit=[], forecast=forecast, lead_time_days=5)
    assert pred.days_to_stockout == 5
    assert pred.status == "CRITICAL"
    assert pred.probability_within_lead_time == 1.0


def test_zero_demand_never_stocks_out() -> None:
    """Zero historical demand never stocks out when stock_on_hand > 0."""
    history = _build_series([0] * 40)
    forecast = forecast_demand(history, horizon_days=30)

    assert forecast.avg_daily_forecast == 0.0
    pred = predict_stockout(stock_on_hand=10, in_transit=[], forecast=forecast, lead_time_days=5)
    assert pred.days_to_stockout is None
    assert pred.stockout_date is None
    assert pred.status == "OK"
    assert pred.probability_within_lead_time == 0.0


def test_in_transit_stock_delays_stockout() -> None:
    """Scheduled in-transit arrival prior to depletion delays stockout date."""
    history = _build_series([10] * 60)
    forecast = forecast_demand(history, horizon_days=30)
    day_two = forecast.daily_points[1].date

    baseline = predict_stockout(stock_on_hand=25, in_transit=[], forecast=forecast, lead_time_days=5)
    assert baseline.days_to_stockout == 2

    po = InTransitOrder(
        po_id="PO-TEST-1",
        facility_id="FAC-TEST",
        medicine_id="MED-TEST",
        qty=40,
        order_date=day_two - timedelta(days=3),
        expected_arrival_date=day_two,
        days_until_arrival=2,
        supplier_name="Test Supplier",
    )
    delayed = predict_stockout(stock_on_hand=25, in_transit=[po], forecast=forecast, lead_time_days=5)
    assert delayed.days_to_stockout == 6
    assert delayed.days_to_stockout > baseline.days_to_stockout


def test_facility_a_medicine_x_is_critical_around_four_days() -> None:
    """Brief scenario: Facility A Medicine X (MED-AMOX) is CRITICAL at 4 days (floor)."""
    store = initialize_store(seed=42)
    detail = evaluate_facility_medicine(store, facility_id="FAC-A", medicine_id="MED-AMOX")

    assert detail.stock_on_hand == 5
    assert detail.stockout.status == "CRITICAL"
    assert detail.stockout.days_to_stockout == 4
    assert detail.stockout.probability_within_lead_time > 0.5
    assert detail.forecast.backtest_wape >= 0.0
    assert detail.forecast.backtest_mae >= 0.0


def test_facility_b_ors_gap_days_and_lead_time_probability() -> None:
    """FAC-B / MED-ORS depletes before expected arrival -> gap >= 1 day and prob > 50%."""
    store = initialize_store(seed=42)
    detail = evaluate_facility_medicine(store, facility_id="FAC-B", medicine_id="MED-ORS")

    assert detail.stock_on_hand == 10
    assert detail.stockout.status == "CRITICAL"
    assert detail.stockout.stockout_gap_days >= 1
    assert detail.stockout.probability_within_lead_time > 0.5


def test_detect_anomalies_flags_surge_event() -> None:
    """Anomaly detector flags days exceeding mean + 3*std including FAC-A CEFT surge."""
    series = _build_series([10] * 170 + [60] * 3)
    flagged = detect_anomalies(series, z_threshold=3.0)
    assert len(flagged) == 3
    assert all(a.qty == 60 and a.z_score > 3.0 for a in flagged)

    store = initialize_store(seed=42)
    ceft_detail = evaluate_facility_medicine(store, facility_id="FAC-A", medicine_id="MED-CEFT")
    assert len(ceft_detail.anomalies) >= 3


def test_stockout_warning_and_ok_thresholds() -> None:
    """Verify WARNING (<=14d) and OK (>14d) classification thresholds."""
    history = _build_series([10] * 60)
    forecast = forecast_demand(history, horizon_days=30)

    warn_pred = predict_stockout(stock_on_hand=100, in_transit=[], forecast=forecast, lead_time_days=5)
    assert warn_pred.days_to_stockout == 10
    assert warn_pred.status == "WARNING"

    ok_pred = predict_stockout(stock_on_hand=200, in_transit=[], forecast=forecast, lead_time_days=5)
    assert ok_pred.days_to_stockout == 20
    assert ok_pred.status == "OK"


def test_prediction_api_endpoints() -> None:
    """GET /api/predictions/stockouts and /api/predictions/{fid}/{mid} return valid data."""
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="20/minute",
    )
    with TestClient(create_app(custom_settings=settings)) as client:
        all_resp = client.get("/api/predictions/stockouts")
        assert all_resp.status_code == 200
        rows = all_resp.json()
        assert len(rows) == 72

        # Sorted by urgency: all CRITICAL before WARNING before OK
        order = {"CRITICAL": 0, "WARNING": 1, "OK": 2}
        ranks = [order[r["status"]] for r in rows]
        assert ranks == sorted(ranks)

        detail_resp = client.get("/api/predictions/FAC-A/MED-AMOX")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert len(detail["history"]) == 180
        assert len(detail["forecast"]["daily_points"]) == 30
        assert detail["stockout"]["status"] == "CRITICAL"

        assert client.get("/api/predictions/FAC-NOPE/MED-AMOX").status_code == 404
        assert client.get("/api/predictions/bad$id/MED-AMOX").status_code == 422
