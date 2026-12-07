"""Tests verifying production Dockerfile, .dockerignore, pinned deps, and Cloud Run docs."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_dockerfile_production_hardening() -> None:
    """Dockerfile uses python:3.11-slim, non-root user, and uvicorn on PORT."""
    dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "uvicorn app.main:app" in dockerfile
    assert "${PORT:-8080}" in dockerfile
    assert "COPY static ./static" in dockerfile


def test_requirements_exclude_dev_deps_and_pin_versions() -> None:
    """Production requirements.txt pins all versions and excludes pytest dev deps."""
    prod_reqs = [
        line.strip()
        for line in (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert all("==" in req for req in prod_reqs)
    lowered = " ".join(prod_reqs).lower()
    assert "pytest" not in lowered


def test_dockerignore_excludes_sensitive_and_dev_files() -> None:
    """Verify .dockerignore excludes secrets, venvs, caches, and tests."""
    ignored = set(
        (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8").splitlines()
    )
    for expected in (".env", ".git", "venv", "__pycache__", "tests", "requirements-dev.txt"):
        assert expected in ignored


def test_readme_contains_cloud_run_deploy_instructions() -> None:
    """README includes Deploy to Cloud Run section, Secret Manager steps, and deploy command."""
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "## Deploy to Cloud Run" in readme
    assert "gcloud secrets create gemini-api-key" in readme
    assert (
        "gcloud run deploy medsupply-ai --source . --region asia-south1 "
        "--allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-api-key:latest"
    ) in readme
