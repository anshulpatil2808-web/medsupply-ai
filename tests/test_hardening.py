"""Security hardening, header, CORS, input validation, and global error tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.ai.explainer import SYSTEM_INSTRUCTION, sanitize_user_question
from app.config import Settings
from app.main import create_app

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_app(allowed_origins: tuple[str, ...] = ("http://localhost:8080",)):
    settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=allowed_origins,
        simulation_seed=42,
        ai_rate_limit="10/minute",
    )
    return create_app(custom_settings=settings)


def test_security_headers_and_csp_on_responses() -> None:
    """All responses include strict security headers and Chart.js CDN CSP."""
    with TestClient(_make_app()) as client:
        for path in ("/", "/api/health"):
            resp = client.get(path)
            assert resp.status_code == 200
            csp = resp.headers["content-security-policy"]
            assert "'self'" in csp
            assert "https://cdn.jsdelivr.net" in csp
            assert "frame-ancestors 'none'" in csp
            assert resp.headers["x-content-type-options"] == "nosniff"
            assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
            assert resp.headers["x-frame-options"] == "DENY"
            assert "permissions-policy" in resp.headers
            assert "geolocation=()" in resp.headers["permissions-policy"]
            assert resp.headers["strict-transport-security"] == "max-age=31536000; includeSubDomains"
            assert resp.headers["cross-origin-opener-policy"] == "same-origin"
            assert resp.headers["x-permitted-cross-domain-policies"] == "none"
            if path.startswith("/api/"):
                assert resp.headers["cache-control"] == "no-store"

        gzip_resp = client.get(
            "/api/predictions/stockouts",
            headers={"Accept-Encoding": "gzip"},
        )
        assert gzip_resp.status_code == 200
        assert gzip_resp.headers.get("content-encoding") == "gzip"

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
        docs_csp = docs_resp.headers["content-security-policy"]
        assert "https://cdn.jsdelivr.net" in docs_csp
        assert "'unsafe-inline'" in docs_csp
        assert "'unsafe-inline'" not in client.get("/").headers["content-security-policy"]

    prod_settings = Settings(
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        port=8080,
        allowed_origins=("http://localhost:8080",),
        simulation_seed=42,
        ai_rate_limit="10/minute",
        env="production",
    )
    with TestClient(create_app(custom_settings=prod_settings)) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/redoc").status_code == 404


def test_cors_restricted_to_configured_origins() -> None:
    """CORS permits configured origins and omits allow-origin for untrusted origins."""
    with TestClient(_make_app(("https://medsupply.example",))) as client:
        ok = client.get("/api/health", headers={"Origin": "https://medsupply.example"})
        assert ok.headers.get("access-control-allow-origin") == "https://medsupply.example"

        blocked = client.get("/api/health", headers={"Origin": "https://attacker.example"})
        assert "access-control-allow-origin" not in blocked.headers


def test_404_on_unknown_facility_and_422_on_bad_params() -> None:
    """Unknown IDs return clear 404 errors and malformed params return 422."""
    with TestClient(_make_app()) as client:
        for url in (
            "/api/inventory?facility_id=FAC-UNKNOWN",
            "/api/inventory?medicine_id=MED-UNKNOWN",
            "/api/consumption?facility_id=FAC-UNKNOWN",
            "/api/predictions/FAC-UNKNOWN/MED-AMOX",
            "/api/predictions/FAC-A/MED-UNKNOWN",
            "/api/ai/explain/FAC-UNKNOWN/MED-AMOX",
        ):
            r = client.get(url)
            assert r.status_code == 404
            assert "detail" in r.json()

        assert client.get("/api/consumption?days=365").status_code == 200
        assert client.get("/api/consumption?days=%20").status_code == 200
        assert client.get("/api/consumption?facility_id=FAC-A").status_code == 200
        assert client.get("/api/consumption?medicine_id=MED-AMOX").status_code == 200
        assert client.get("/api/consumption?days=0").status_code == 422
        assert client.get("/api/consumption?days=366").status_code == 422
        assert client.get("/api/consumption?days=abc").status_code == 422
        assert client.get("/api/inventory?facility_id=bad$id!").status_code == 422
        assert client.post("/api/ai/ask", json={"question": "x" * 501}).status_code == 422
        pending = client.get("/api/redistribution/proposals?status=PENDING_APPROVAL").json()
        assert (
            client.post(
                f"/api/redistribution/proposals/{pending[0]['id']}/approve",
                json={"approver_name": "   ", "reason": "ok"},
            ).status_code
            == 422
        )
        assert client.get("/api/predictions/bad$id/MED-AMOX").status_code == 422


def test_question_sanitization_and_prompt_injection_guard() -> None:
    """Control characters are stripped and system instruction includes injection guard."""
    dirty = "What\x00 is\x07 the\x1b risk\n\tfor Facility A?"
    cleaned = sanitize_user_question(dirty)
    assert cleaned == "What is the risk for Facility A?"
    assert len(sanitize_user_question("a" * 700)) == 500
    assert "untrusted data" in SYSTEM_INSTRUCTION.lower()

    with TestClient(_make_app()) as client:
        assert client.post("/api/ai/ask", json={"question": "\x00\x07\x1b"}).status_code == 422
        ok = client.post(
            "/api/ai/ask",
            json={"question": "Why\x00 is Facility A\x07 critical?"},
        )
        assert ok.status_code == 200


def test_global_exception_handler_hides_stack_trace() -> None:
    """Unhandled exceptions return JSON 500 without stack trace leakage."""
    app = _make_app()

    @app.get("/api/_test_boom")
    def boom() -> None:
        raise RuntimeError("Simulated internal secret path /etc/shadow")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/api/_test_boom")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error."}
        assert "Traceback" not in resp.text
        assert "RuntimeError" not in resp.text


def test_gitignore_excludes_env_and_no_secrets_in_source() -> None:
    """Verify .gitignore excludes .env and no hardcoded Gemini/API keys exist in app/."""
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()

    for py_file in (ROOT_DIR / "app").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "AIzaSy" not in content
