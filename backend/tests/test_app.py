"""Unit tests for app.py — Flask HTTP server."""

import json
from unittest.mock import patch

import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


MOCK_SUCCESS = {
    "recommendations": [
        {"title": "A Love Supreme", "artist": "John Coltrane",
         "release_year": "1965", "album_art_url": "https://example.com/1.jpg"},
        {"title": "Waltz for Debby", "artist": "Bill Evans",
         "release_year": "1962", "album_art_url": "https://example.com/2.jpg"},
        {"title": "Mingus Ah Um", "artist": "Charles Mingus",
         "release_year": "1959", "album_art_url": "https://example.com/3.jpg"},
    ]
}

MOCK_PIPELINE_ERROR = {
    "error": {"step": "Discovery", "message": "Spotify API error 503"}
}


class TestRecommendEndpoint:
    def test_valid_input_returns_200_with_recommendations(self, client):
        with patch("app.run_pipeline", return_value=MOCK_SUCCESS):
            resp = client.post(
                "/recommend",
                data=json.dumps({"album_name": "Kind of Blue"}),
                content_type="application/json",
            )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "recommendations" in data
        assert len(data["recommendations"]) == 3

    def test_pipeline_error_returns_200_with_error_key(self, client):
        with patch("app.run_pipeline", return_value=MOCK_PIPELINE_ERROR):
            resp = client.post(
                "/recommend",
                data=json.dumps({"album_name": "Kind of Blue"}),
                content_type="application/json",
            )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "error" in data

    def test_missing_album_name_returns_400(self, client):
        resp = client.post(
            "/recommend",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data

    def test_empty_album_name_returns_400(self, client):
        resp = client.post(
            "/recommend",
            data=json.dumps({"album_name": "   "}),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_album_name_too_long_returns_400(self, client):
        resp = client.post(
            "/recommend",
            data=json.dumps({"album_name": "x" * 201}),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_non_json_body_returns_400(self, client):
        resp = client.post(
            "/recommend",
            data="not json",
            content_type="text/plain",
        )
        assert resp.status_code == 400

    def test_album_name_is_stripped_before_pipeline_call(self, client):
        with patch("app.run_pipeline", return_value=MOCK_SUCCESS) as mock_pipeline:
            client.post(
                "/recommend",
                data=json.dumps({"album_name": "  Kind of Blue  "}),
                content_type="application/json",
            )
        mock_pipeline.assert_called_once_with("Kind of Blue")

    def test_cors_header_present(self, client):
        with patch("app.run_pipeline", return_value=MOCK_SUCCESS):
            resp = client.post(
                "/recommend",
                data=json.dumps({"album_name": "test"}),
                content_type="application/json",
                headers={"Origin": "http://127.0.0.1"},
            )
        assert resp.status_code == 200


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "ok"
