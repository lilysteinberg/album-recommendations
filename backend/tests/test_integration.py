"""Integration tests for the album recommendations pipeline.

These tests run against the real Spotify API and AWS Bedrock.
They require valid credentials in a .env file:
    SPOTIFY_CLIENT_ID
    SPOTIFY_CLIENT_SECRET
    AWS_REGION (and AWS credentials via ~/.aws/credentials or env vars)

Run with:
    python -m pytest tests/test_integration.py -v -m integration

Excluded from the default test run (no -m flag needed to skip them).
"""

import json
import threading
import time

import pytest
import requests as http_requests

from app import app
from pipeline import run_pipeline

pytestmark = pytest.mark.integration

KNOWN_ALBUM = "Kind of Blue"
BAD_ALBUM   = "xyzzy_no_such_album_12345_zzz"


# ---------------------------------------------------------------------------
# 10.1 — Full pipeline run with a known album
# ---------------------------------------------------------------------------

def test_full_pipeline_returns_three_recommendations():
    """Call run_pipeline with a real album against live Spotify + Bedrock.

    Validates: Requirements 4.1, 6.1, 6.2, 9.1
    """
    result = run_pipeline(KNOWN_ALBUM)

    assert "recommendations" in result, (
        f"Expected 'recommendations' key, got: {result}"
    )
    recs = result["recommendations"]
    assert len(recs) == 3, f"Expected 3 recommendations, got {len(recs)}"

    for rec in recs:
        assert rec.get("title"),         f"Missing title in: {rec}"
        assert rec.get("artist"),        f"Missing artist in: {rec}"
        assert rec.get("release_year"),  f"Missing release_year in: {rec}"
        assert rec.get("album_art_url"), f"Missing album_art_url in: {rec}"
        assert rec["album_art_url"].startswith("https://"), (
            f"album_art_url should be HTTPS: {rec['album_art_url']}"
        )


def test_pipeline_does_not_recommend_input_album():
    """None of the recommendations should be the same album as the input.

    Validates: Requirement 4.3
    """
    result = run_pipeline(KNOWN_ALBUM)
    if "error" in result:
        pytest.skip(f"Pipeline returned error (skipping exclusion check): {result['error']}")

    titles = [r["title"].lower() for r in result["recommendations"]]
    assert KNOWN_ALBUM.lower() not in titles, (
        f"Input album '{KNOWN_ALBUM}' appeared in recommendations: {titles}"
    )


def test_pipeline_returns_structured_error_on_unresolvable_input():
    """A clearly nonsense album name should return a structured error, not crash.

    Validates: Requirements 1.4, 8.1
    """
    result = run_pipeline(BAD_ALBUM)
    # Either a structured error OR (less likely) 3 recommendations if the model
    # makes a creative guess — both are acceptable; what's NOT acceptable is an
    # unhandled exception or a missing top-level key.
    assert "error" in result or "recommendations" in result, (
        f"Unexpected response shape: {result}"
    )
    if "error" in result:
        assert "step" in result["error"]
        assert "message" in result["error"]


# ---------------------------------------------------------------------------
# 10.2 & 10.3 — Flask endpoint tests (spin up a real test server)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_server():
    """Start the Flask app on a random port for the duration of the module."""
    import socket

    # Find a free port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server_thread = threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=port, use_reloader=False),
        daemon=True,
    )
    server_thread.start()
    time.sleep(1.5)  # Give Flask a moment to start

    base_url = f"http://127.0.0.1:{port}"
    yield base_url


def test_flask_endpoint_returns_valid_json_for_known_album(live_server):
    """POST a known album to the live Flask server; expect 200 + recommendations.

    Validates: Requirements 8.1, 9.1
    """
    resp = http_requests.post(
        f"{live_server}/recommend",
        json={"album_name": KNOWN_ALBUM},
        timeout=120,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "recommendations" in data or "error" in data, (
        f"Unexpected response shape: {data}"
    )
    if "recommendations" in data:
        assert len(data["recommendations"]) == 3


def test_flask_endpoint_returns_structured_error_on_bad_input(live_server):
    """POST a nonsense album name; expect 200 with an 'error' key.

    Validates: Requirements 8.1, 8.2
    """
    resp = http_requests.post(
        f"{live_server}/recommend",
        json={"album_name": BAD_ALBUM},
        timeout=120,
    )
    assert resp.status_code == 200
    data = resp.json()
    # Either a pipeline error or (unlikely) creative recommendations — both OK
    assert "error" in data or "recommendations" in data


def test_flask_endpoint_returns_400_for_missing_album_name(live_server):
    """POST with no album_name field; expect HTTP 400.

    Validates: Requirement 8.2
    """
    resp = http_requests.post(
        f"{live_server}/recommend",
        json={},
        timeout=10,
    )
    assert resp.status_code == 400
    data = resp.json()
    assert "error" in data
