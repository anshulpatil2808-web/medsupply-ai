"""Frontend integration, accessibility structure, and XSS-safety checks."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ROOT_DIR = Path(__file__).resolve().parent.parent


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


def test_frontend_routes_and_accessibility_landmarks() -> None:
    """Index, CSS, and JS serve cleanly and include WCAG 2.1 AA + SRI structures."""
    with _client() as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        html = html_resp.text
        assert html.count("<h1>") == 1
        assert "Skip to main content" in html
        assert "Simulated data" in html
        assert 'integrity="sha384-zYPBGXwO4633CABX/5Spf6emCKUJCfoOkhOMYyxMsatqQZPnDblmmOewfjsIVWCM"' in html
        assert 'integrity="sha384-cxOPjt7s7Iz04uaHJceBmS+qpjv2JkIHNVcuOrM+YHwZOmJGBXI00mdUXEq65HTH"' in html
        assert 'integrity="sha384-sHL9NAb7lN7rfvG5lfHpm643Xkcjzp4jFvuavGOndn6pjVqS6ny56CAt3nsEVT4H"' in html
        assert 'aria-live="polite"' in html
        assert 'id="stockout-chart-sr-table"' in html
        assert 'id="network-map"' in html
        assert 'id="map-sr-facilities"' in html
        assert 'id="map-sr-transfers"' in html
        assert 'id="briefing-panel"' in html
        assert 'id="briefing-bullets"' in html
        assert 'id="ai-status-indicator"' in html
        assert 'id="theme-toggle-btn"' in html
        assert 'id="app-sidebar"' in html
        assert 'id="pair-drawer"' in html
        assert 'id="impact-days-prevented"' in html
        assert 'id="ai-chat-thread"' in html
        assert 'id="tab-about"' in html
        assert 'id="panel-about"' in html
        assert 'id="about-medicines-body"' in html
        assert "Anshul Patil" in html
        assert "suggestion-chip" in html
        assert "Critical stockout predictions" in html
        assert '<span aria-hidden="true">→</span>' in html
        assert '<span aria-hidden="true">↑</span>' in html
        assert "IMMEDIATE" not in html
        assert '<option value="NORMAL">NORMAL</option>' in html
        assert "`" not in html
        assert "<strong>1. " not in html
        assert "<style" not in html.lower()
        assert 'style="' not in html.lower()
        assert "tile.openstreetmap.org" in html_resp.headers["content-security-policy"]
        for tab_name in (
            "Overview",
            "Stockouts",
            "Expiry",
            "Redistribution",
            "Procurement",
            "Ask AI",
            "About",
        ):
            assert tab_name in html

        css_text = client.get("/static/styles.css").text
        assert "filter: brightness" not in css_text
        assert "font-size: var(--text-xs);" in css_text
        assert ".lvl-NORMAL" in css_text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/favicon.ico").status_code == 204
        assert "no-cache" in html_resp.headers.get("cache-control", "")

        static_total_bytes = sum(
            (ROOT_DIR / "static" / name).stat().st_size
            for name in ("index.html", "styles.css", "app.js")
        )
        assert static_total_bytes < 300 * 1024


def test_frontend_js_has_no_unsafe_dom_sinks() -> None:
    """Verify static/app.js never uses innerHTML, insertAdjacentHTML, or eval."""
    js_text = (ROOT_DIR / "static" / "app.js").read_text(encoding="utf-8")
    assert ".innerHTML" not in js_text
    assert ".outerHTML" not in js_text
    assert "insertAdjacentHTML" not in js_text
    assert "eval(" not in js_text
    assert "textContent" in js_text
    assert "fmtUsd" not in js_text
    assert "fmtInr" in js_text
    assert "Forecast error (WAPE)" in js_text
    assert 'MEDIUM: "MED"' in js_text
    assert 'NORMAL: "[●]"' in js_text
    assert "IMMEDIATE:" not in js_text
    assert "trapDrawerFocus" in js_text
    assert '"aria-describedby", "heatmap-tooltip"' in js_text

    static_bytes = sum(p.stat().st_size for p in (ROOT_DIR / "static").iterdir() if p.is_file())
    assert static_bytes < 300 * 1024
