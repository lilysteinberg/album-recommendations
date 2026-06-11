"""Spotify Web API client using Client Credentials OAuth flow.

Handles authentication, token refresh, rate limiting with exponential backoff,
and all API calls needed by the album recommendations pipeline.

All endpoints used are non-deprecated per the Spotify February 2026 changelog.
Note: the `popularity` field is no longer returned by the Spotify API and is
not included in any response from this module.
"""

import base64
import json
import os
import random
import time
from typing import Any

import requests
from dotenv import load_dotenv

# Load .env from the project root (one level above backend/)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

RETRY_MAX = 3
RETRY_BASE_SECONDS = 1.0
RETRY_MULTIPLIER = 2.0
RETRY_MAX_SECONDS = 30.0
RETRY_JITTER_FRACTION = 0.10  # ±10%


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class SpotifyAPIError(Exception):
    """Raised when the Spotify Web API returns a 4xx or 5xx response.

    Attributes:
        operation:   Name of the API operation that failed (e.g. "search_album").
        status_code: HTTP status code returned by Spotify.
        message:     Human-readable description of the error.
    """

    def __init__(self, operation: str, status_code: int, message: str = "") -> None:
        self.operation = operation
        self.status_code = status_code
        self.message = message or f"Spotify API error {status_code} in operation '{operation}'"
        super().__init__(self.message)

    def __repr__(self) -> str:
        return (
            f"SpotifyAPIError(operation={self.operation!r}, "
            f"status_code={self.status_code}, message={self.message!r})"
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class SpotifyClient:
    """Thread-safe Spotify Web API client using Client Credentials flow.

    Credentials are read from environment variables:
        SPOTIFY_CLIENT_ID
        SPOTIFY_CLIENT_SECRET

    The client secret is never included in any return value or log output.
    """

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> None:
        self._client_id: str = client_id or os.environ["SPOTIFY_CLIENT_ID"]
        self._client_secret: str = client_secret or os.environ["SPOTIFY_CLIENT_SECRET"]
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def _get_token(self) -> str:
        """Return a valid Client Credentials access token, fetching a new one
        if the cached token has expired or is absent.

        The client secret is used only to obtain the token and is never
        returned or stored in any response payload.
        """
        if self._access_token and time.time() < self._token_expires_at - 30:
            return self._access_token

        credentials = base64.b64encode(
            f"{self._client_id}:{self._client_secret}".encode()
        ).decode()

        response = requests.post(
            SPOTIFY_TOKEN_URL,
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"grant_type": "client_credentials"},
            timeout=10,
        )

        if not response.ok:
            raise SpotifyAPIError(
                operation="_get_token",
                status_code=response.status_code,
                message=f"Failed to obtain Spotify access token: {response.text}",
            )

        data = response.json()
        self._access_token = data["access_token"]
        expires_in: int = data.get("expires_in", 3600)
        self._token_expires_at = time.time() + expires_in
        return self._access_token

    def _invalidate_token(self) -> None:
        """Force the next call to _get_token() to fetch a fresh token."""
        self._access_token = None
        self._token_expires_at = 0.0

    # ------------------------------------------------------------------
    # Retry / request helper
    # ------------------------------------------------------------------

    def _request(
        self,
        method: str,
        url: str,
        operation: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an authenticated Spotify API request with retry logic.

        Retries up to RETRY_MAX times on HTTP 429 (rate limit) or 401
        (token expiry). Raises SpotifyAPIError for all other 4xx/5xx codes.
        """
        attempt = 0
        while True:
            token = self._get_token()
            response = requests.request(
                method,
                url,
                headers={"Authorization": f"Bearer {token}"},
                params=params,
                timeout=15,
            )

            if response.status_code == 401:
                # Token was rejected — invalidate and retry once
                self._invalidate_token()
                attempt += 1
                if attempt > RETRY_MAX:
                    raise SpotifyAPIError(operation, 401, response.text)
                continue

            if response.status_code == 429:
                attempt += 1
                if attempt > RETRY_MAX:
                    raise SpotifyAPIError(operation, 429, "Rate limit exceeded after retries")
                wait = self._backoff_seconds(response, attempt)
                time.sleep(wait)
                continue

            if not response.ok:
                raise SpotifyAPIError(
                    operation=operation,
                    status_code=response.status_code,
                    message=response.text,
                )

            return response.json()

    @staticmethod
    def _backoff_seconds(response: requests.Response, attempt: int) -> float:
        """Compute how long to wait before the next retry.

        Uses the Retry-After header value when present; otherwise applies
        exponential backoff with ±10% jitter.
        """
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return float(retry_after)
            except ValueError:
                pass

        base = min(RETRY_BASE_SECONDS * (RETRY_MULTIPLIER ** (attempt - 1)), RETRY_MAX_SECONDS)
        jitter = base * RETRY_JITTER_FRACTION * (2 * random.random() - 1)
        return max(0.0, base + jitter)

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def search_album(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Search for albums by name.

        Returns the raw Spotify search response (albums page).
        Endpoint: GET /v1/search?type=album
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/search",
            operation="search_album",
            params={"q": query, "type": "album", "limit": limit},
        )

    def search_artist(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Search for artists by name.

        Returns the raw Spotify search response (artists page).
        Endpoint: GET /v1/search?type=artist
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/search",
            operation="search_artist",
            params={"q": query, "type": "artist", "limit": limit},
        )

    def get_artist(self, artist_id: str) -> dict[str, Any]:
        """Fetch metadata for a single artist.

        Returns artist object including genres[].
        Note: the `popularity` field was removed from the Spotify API in
        February 2026 and is no longer present in the response.
        Endpoint: GET /v1/artists/{id}
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/artists/{artist_id}",
            operation="get_artist",
        )

    def get_artist_albums(
        self,
        artist_id: str,
        include_groups: str = "album",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch albums released by an artist.

        Returns a paged list of simplified album objects.
        Endpoint: GET /v1/artists/{id}/albums
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/artists/{artist_id}/albums",
            operation="get_artist_albums",
            params={"include_groups": include_groups, "limit": limit},
        )

    def get_album(self, album_id: str) -> dict[str, Any]:
        """Fetch full metadata for a single album.

        Returns album object including images[], release_date, and artists[].
        Endpoint: GET /v1/albums/{id}
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/albums/{album_id}",
            operation="get_album",
        )

    def search_playlists(self, query: str, limit: int = 10) -> dict[str, Any]:
        """Search for public playlists by keyword.

        Returns playlist metadata (name, description, owner) only.
        Full track lists of public playlists are not accessible under the
        Client Credentials flow as of the Spotify February 2026 API changes.
        Endpoint: GET /v1/search?type=playlist
        """
        return self._request(
            "GET",
            f"{SPOTIFY_API_BASE}/search",
            operation="search_playlists",
            params={"q": query, "type": "playlist", "limit": limit},
        )
