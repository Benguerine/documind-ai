"""HTTP layer: CORS (A7), non-blocking routes (C4), upload sanitization and limits (C5, C7)."""

from __future__ import annotations

import inspect

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.config import get_settings
from app.database import get_db
from app.main import create_app


@pytest.fixture
def client(db):
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    # no `with`: the lifespan (model loading) does not run
    return TestClient(app)


# ---------------------------------------------------------------- A7


def test_cross_origin_request_gets_no_cors_header(client):
    resp = client.get("/upload", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in resp.headers


def test_cross_origin_preflight_gets_no_cors_header(client):
    resp = client.options(
        "/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-allow-credentials" not in resp.headers


def test_web_interface_is_served_same_origin(client):
    resp = client.get("/")
    assert resp.status_code == 200 and "DocuMind" in resp.text


# ---------------------------------------------------------------- C4


def test_blocking_routes_are_plain_def():
    """FastAPI runs `def` routes in its threadpool; `async def` ones run on the event loop."""
    app = create_app()
    blocking = {
        ("/chat", "POST"),
        ("/chat/history/{session_id}", "GET"),
        ("/upload", "POST"),
        ("/upload", "GET"),
        ("/feedback", "POST"),
        ("/feedback/summary", "GET"),
    }
    seen = set()
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in route.methods:
                if (route.path, method) in blocking:
                    seen.add((route.path, method))
                    assert not inspect.iscoroutinefunction(route.endpoint), route.path
    assert seen == blocking


# ---------------------------------------------------------------- C5 / C7 upload


def test_upload_strips_directories_from_the_filename(client):
    resp = client.post(
        "/upload",
        files={"file": ("..\\..\\evil/notes.md", b"# Titre\n\nDu texte.", "text/markdown")},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["filename"] == "notes.md" and body["status"] == "indexed"
    upload_dir = get_settings().upload_path
    assert sorted(p.name for p in upload_dir.iterdir()) == ["notes.md"]  # no temp left


def test_upload_rejects_unsupported_extension(client):
    resp = client.post("/upload", files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]
    assert list(get_settings().upload_path.iterdir()) == []


def test_upload_enforces_the_size_limit(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    get_settings.cache_clear()
    too_big = b"a" * (1024 * 1024 + 1)
    resp = client.post("/upload", files={"file": ("big.txt", too_big, "text/plain")})
    assert resp.status_code == 400
    assert "maximum upload size" in resp.json()["detail"]
    assert list(get_settings().upload_path.iterdir()) == []


def test_upload_of_empty_document_returns_400(client):
    resp = client.post("/upload", files={"file": ("vide.md", b"# Titre seul", "text/markdown")})
    assert resp.status_code == 400
    assert "No text could be extracted" in resp.json()["detail"]
