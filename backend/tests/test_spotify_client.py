"""Tests for spotify_client.py — unit tests and property-based tests.

Property tests use Hypothesis with settings(max_examples=100).
Each property test is tagged with a comment referencing the design property.
"""

import json
import time
from unittest.mock import MagicMock, call, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from spotify_client import RETRY_BASE_SECONDS, RETRY_MAX_SECONDS, RETRY_MULTIPLIER, SpotifyAPIError, SpotifyClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_CLIENT_ID = "test_client_id_abc123"
FAKE_CLIENT_SECRET = "super_secret_value_xyz789"  # noqa: S105 — test fixture only


def make_client() -> SpotifyClient:
    return SpotifyClient(client_id=FAKE_CLIENT_ID, client_secret=FAKE_CLIENT_SECRET)


def mock_token_response(token: str = "fake_token", expires_in: int = 3600) -> MagicMock:
    resp = MagicMock()
    resp.ok = True
    resp.status_code = 200
    resp.json.return_value = {"access_token": token, "expires_in": expires_in, "token_type": "Bearer"}
    return resp


def mock_api_response(body: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = status_code < 400
    resp.status_code = status_code
    resp.json.return_value = body
    resp.text = json.dumps(body)
    resp.headers = {}
    return resp


def mock_error_response(status_code: int, retry_after: str | None = None) -> MagicMock:
    resp = MagicMock()
    resp.ok = False
    resp.status_code = status_code
    resp.json.return_value = {"error": {"status": status_code, "message": "error"}}
    resp.text = f'{{"error": {{"status": {status_code}}}}}'
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    resp.headers = headers
    return resp


# ---------------------------------------------------------------------------
# Unit tests — SpotifyAPIError
# ---------------------------------------------------------------------------


class TestSpotifyAPIError:
    def test_stores_operation_and_status_code(self):
        err = SpotifyAPIError(operation="search_album", status_code=404)
        assert err.operation == "search_album"
        assert err.status_code == 404

    def test_default_message_includes_operation_and_code(self):
        err = SpotifyAPIError(operation="get_artist", status_code=500)
        assert "get_artist" in str(err)
        assert "500" in str(err)

    def test_custom_message_is_used(self):
        err = SpotifyAPIError(operation="get_album", status_code=403, message="Forbidden")
        assert str(err) == "Forbidden"

    def test_is_exception(self):
        with pytest.raises(SpotifyAPIError):
            raise SpotifyAPIError("op", 400)


# ---------------------------------------------------------------------------
# Unit tests — _get_token
# ---------------------------------------------------------------------------


class TestGetToken:
    def test_fetches_token_on_first_call(self):
        client = make_client()
        with patch("spotify_client.requests.post", return_value=mock_token_response("tok1")) as mock_post:
            token = client._get_token()
        assert token == "tok1"
        mock_post.assert_called_once()

    def test_caches_token_on_subsequent_calls(self):
        client = make_client()
        with patch("spotify_client.requests.post", return_value=mock_token_response("tok1")) as mock_post:
            t1 = client._get_token()
            t2 = client._get_token()
        assert t1 == t2 == "tok1"
        mock_post.assert_called_once()  # only one HTTP call

    def test_refreshes_when_token_expired(self):
        client = make_client()
        with patch("spotify_client.requests.post", return_value=mock_token_response("tok1")):
            client._get_token()
        # Force expiry
        client._token_expires_at = time.time() - 1
        with patch("spotify_client.requests.post", return_value=mock_token_response("tok2")) as mock_post2:
            token = client._get_token()
        assert token == "tok2"
        mock_post2.assert_called_once()

    def test_raises_spotify_api_error_on_token_failure(self):
        client = make_client()
        bad_resp = MagicMock()
        bad_resp.ok = False
        bad_resp.status_code = 401
        bad_resp.text = "Unauthorized"
        with patch("spotify_client.requests.post", return_value=bad_resp):
            with pytest.raises(SpotifyAPIError) as exc_info:
                client._get_token()
        assert exc_info.value.status_code == 401
        assert exc_info.value.operation == "_get_token"


# ---------------------------------------------------------------------------
# Unit tests — public API methods
# ---------------------------------------------------------------------------


class TestPublicMethods:
    def _patched_client(self, api_body: dict, status_code: int = 200):
        """Return a client whose _request method returns api_body."""
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        with patch("spotify_client.requests.request", return_value=mock_api_response(api_body, status_code)):
            yield client

    def test_search_album_returns_dict(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        body = {"albums": {"items": [{"id": "abc", "name": "Test Album"}]}}
        with patch("spotify_client.requests.request", return_value=mock_api_response(body)):
            result = client.search_album("Test Album")
        assert "albums" in result

    def test_get_album_returns_dict_with_images(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        body = {
            "id": "album123",
            "name": "Kind of Blue",
            "release_date": "1959-08-17",
            "images": [{"url": "https://example.com/art.jpg", "height": 640, "width": 640}],
            "artists": [{"name": "Miles Davis"}],
        }
        with patch("spotify_client.requests.request", return_value=mock_api_response(body)):
            result = client.get_album("album123")
        assert result["name"] == "Kind of Blue"
        assert result["images"][0]["url"] == "https://example.com/art.jpg"

    def test_search_playlists_returns_playlist_metadata(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        body = {
            "playlists": {
                "items": [
                    {"id": "pl1", "name": "Jazz Essentials", "description": "Classic jazz albums"}
                ]
            }
        }
        with patch("spotify_client.requests.request", return_value=mock_api_response(body)):
            result = client.search_playlists("Miles Davis")
        assert "playlists" in result

    def test_get_artist_does_not_include_popularity(self):
        """Verify we don't accidentally rely on the removed popularity field."""
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        # Spotify no longer returns popularity — simulate that
        body = {"id": "artist1", "name": "Miles Davis", "genres": ["jazz", "cool jazz"]}
        with patch("spotify_client.requests.request", return_value=mock_api_response(body)):
            result = client.get_artist("artist1")
        assert "popularity" not in result
        assert result["genres"] == ["jazz", "cool jazz"]


# ---------------------------------------------------------------------------
# Unit tests — retry / error handling
# ---------------------------------------------------------------------------


class TestRetryAndErrors:
    def test_raises_spotify_api_error_on_404(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        with patch("spotify_client.requests.request", return_value=mock_error_response(404)):
            with pytest.raises(SpotifyAPIError) as exc_info:
                client.search_album("nonexistent")
        assert exc_info.value.status_code == 404
        assert exc_info.value.operation == "search_album"

    def test_raises_spotify_api_error_on_500(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        with patch("spotify_client.requests.request", return_value=mock_error_response(500)):
            with pytest.raises(SpotifyAPIError) as exc_info:
                client.get_album("album1")
        assert exc_info.value.status_code == 500

    def test_auto_refreshes_token_on_401(self):
        """On a 401 from the API, the client should invalidate the token and retry."""
        client = make_client()
        success_body = {"id": "album1", "name": "Test"}
        responses = [
            mock_error_response(401),
            mock_api_response(success_body),
        ]
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            return resp

        with patch("spotify_client.requests.post", return_value=mock_token_response()):
            with patch("spotify_client.requests.request", side_effect=side_effect):
                result = client.get_album("album1")
        assert result["name"] == "Test"

    def test_429_retries_with_retry_after_header(self):
        client = make_client()
        client._get_token = MagicMock(return_value="fake_token")
        success_body = {"albums": {"items": []}}
        responses = [
            mock_error_response(429, retry_after="2"),
            mock_api_response(success_body),
        ]
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            return resp

        with patch("spotify_client.requests.request", side_effect=side_effect):
            with patch("spotify_client.time.sleep") as mock_sleep:
                result = client.search_album("test")
        mock_sleep.assert_called_once_with(2.0)
        assert "albums" in result


# ---------------------------------------------------------------------------
# Property 1: Token refresh on expiry
# Feature: album-recommendations, Property 1: Token refresh on expiry
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(st.integers(min_value=1, max_value=10))
def test_property_1_token_refresh_on_expiry(num_calls):
    """For any SpotifyClient method call where the token has expired or the API
    returns HTTP 401, the client SHALL automatically obtain a new token and
    complete the original request successfully.
    """
    # Feature: album-recommendations, Property 1: Token refresh on expiry
    client = make_client()
    success_body = {"albums": {"items": []}}

    # Simulate: first request returns 401, second succeeds
    responses = [mock_error_response(401), mock_api_response(success_body)]
    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        resp = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return resp

    post_call_count = 0

    def token_side_effect(*args, **kwargs):
        nonlocal post_call_count
        post_call_count += 1
        return mock_token_response(f"token_{post_call_count}")

    with patch("spotify_client.requests.post", side_effect=token_side_effect):
        with patch("spotify_client.requests.request", side_effect=side_effect):
            result = client.search_album("test")

    # Caller receives a successful result, never a raw 401
    assert "albums" in result
    # _get_token was called at least twice (initial + refresh after 401)
    assert post_call_count >= 2


# ---------------------------------------------------------------------------
# Property 2: Rate-limit retry with backoff
# Feature: album-recommendations, Property 2: Rate-limit retry with backoff
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    retry_after=st.one_of(st.none(), st.floats(min_value=0.1, max_value=30.0)),
    attempt=st.integers(min_value=1, max_value=3),
)
def test_property_2_rate_limit_retry_backoff(retry_after, attempt):
    """For any Spotify API call that receives HTTP 429, the client SHALL wait
    for the Retry-After header duration (or exponential backoff when absent)
    before retrying.
    """
    # Feature: album-recommendations, Property 2: Rate-limit retry with backoff
    retry_after_str = str(retry_after) if retry_after is not None else None
    resp = mock_error_response(429, retry_after=retry_after_str)
    wait = SpotifyClient._backoff_seconds(resp, attempt)

    if retry_after is not None:
        # Should use the header value exactly
        assert abs(wait - retry_after) < 0.001
    else:
        # Should use exponential backoff within bounds
        expected_base = min(
            RETRY_BASE_SECONDS * (RETRY_MULTIPLIER ** (attempt - 1)), RETRY_MAX_SECONDS
        )
        jitter_bound = expected_base * 0.10
        assert expected_base - jitter_bound <= wait <= expected_base + jitter_bound


# ---------------------------------------------------------------------------
# Property 3: Spotify error surfaces as structured SpotifyAPIError
# Feature: album-recommendations, Property 3: Spotify error surfaces as structured error
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(status_code=st.integers(min_value=400, max_value=599))
def test_property_3_spotify_error_raises_structured_error(status_code):
    """For any HTTP status code in 4xx–5xx, SpotifyClient SHALL raise a
    SpotifyAPIError with the correct status_code and operation name.
    """
    # Feature: album-recommendations, Property 3: Spotify error surfaces as structured error
    # Skip 401 and 429 — those trigger retry logic, not immediate raise
    if status_code in (401, 429):
        return

    client = make_client()
    client._get_token = MagicMock(return_value="fake_token")

    with patch("spotify_client.requests.request", return_value=mock_error_response(status_code)):
        with pytest.raises(SpotifyAPIError) as exc_info:
            client.search_album("test")

    assert exc_info.value.status_code == status_code
    assert exc_info.value.operation == "search_album"


# ---------------------------------------------------------------------------
# Property 8: Client secret never in response
# Feature: album-recommendations, Property 8: Client secret never in response
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    album_name=st.text(min_size=1, max_size=50),
    extra_field=st.text(min_size=0, max_size=100),
)
def test_property_8_client_secret_never_in_response(album_name, extra_field):
    """For any HTTP response body serialized by the client, the response string
    SHALL NOT contain the Spotify client secret value.
    """
    # Feature: album-recommendations, Property 8: Client secret never in response
    client = make_client()
    client._get_token = MagicMock(return_value="fake_token")

    body = {
        "albums": {
            "items": [{"id": "abc", "name": album_name, "extra": extra_field}]
        }
    }
    with patch("spotify_client.requests.request", return_value=mock_api_response(body)):
        result = client.search_album(album_name)

    serialized = json.dumps(result)
    assert FAKE_CLIENT_SECRET not in serialized
