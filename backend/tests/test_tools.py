"""Unit tests for tools.py — Strands @tool-decorated Spotify wrappers."""

import json
from unittest.mock import MagicMock, patch

import pytest

import tools as tools_module
from spotify_client import SpotifyAPIError, SpotifyClient
from tools import (
    get_album_metadata,
    get_artist_albums,
    get_artist_info,
    search_album_on_spotify,
    search_artists_by_genre,
    search_playlists_by_keyword,
    set_spotify_client,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def mock_spotify_client():
    """Inject a fresh MagicMock SpotifyClient before each test."""
    client = MagicMock(spec=SpotifyClient)
    set_spotify_client(client)
    yield client
    # Reset after test
    tools_module._client = None


# ---------------------------------------------------------------------------
# search_album_on_spotify
# ---------------------------------------------------------------------------


class TestSearchAlbumOnSpotify:
    def test_returns_album_and_artist_ids(self, mock_spotify_client):
        mock_spotify_client.search_album.return_value = {
            "albums": {
                "items": [
                    {
                        "id": "album123",
                        "name": "Kind of Blue",
                        "artists": [{"id": "artist456", "name": "Miles Davis"}],
                    }
                ]
            }
        }
        result = json.loads(search_album_on_spotify("Kind of Blue"))
        assert result["album_id"] == "album123"
        assert result["artist_id"] == "artist456"
        assert result["album_name"] == "Kind of Blue"
        assert result["artist_name"] == "Miles Davis"

    def test_returns_error_when_no_items(self, mock_spotify_client):
        mock_spotify_client.search_album.return_value = {"albums": {"items": []}}
        result = json.loads(search_album_on_spotify("nonexistent album xyz"))
        assert "error" in result

    def test_returns_error_on_spotify_api_error(self, mock_spotify_client):
        mock_spotify_client.search_album.side_effect = SpotifyAPIError(
            "search_album", 503, "Service unavailable"
        )
        result = json.loads(search_album_on_spotify("test"))
        assert "error" in result
        assert result["status_code"] == 503


# ---------------------------------------------------------------------------
# get_artist_info
# ---------------------------------------------------------------------------


class TestGetArtistInfo:
    def test_returns_genres_without_popularity(self, mock_spotify_client):
        mock_spotify_client.get_artist.return_value = {
            "id": "artist456",
            "name": "Miles Davis",
            "genres": ["jazz", "cool jazz", "bebop"],
        }
        result = json.loads(get_artist_info("artist456"))
        assert result["artist_id"] == "artist456"
        assert result["name"] == "Miles Davis"
        assert "jazz" in result["genres"]
        # popularity must NOT be present (removed from Spotify API Feb 2026)
        assert "popularity" not in result

    def test_returns_error_on_api_failure(self, mock_spotify_client):
        mock_spotify_client.get_artist.side_effect = SpotifyAPIError("get_artist", 404)
        result = json.loads(get_artist_info("bad_id"))
        assert "error" in result
        assert result["status_code"] == 404


# ---------------------------------------------------------------------------
# get_artist_albums
# ---------------------------------------------------------------------------


class TestGetArtistAlbums:
    def test_returns_album_list_with_ids_and_years(self, mock_spotify_client):
        mock_spotify_client.get_artist_albums.return_value = {
            "items": [
                {"id": "alb1", "name": "Bitches Brew", "release_date": "1970-03-30"},
                {"id": "alb2", "name": "In a Silent Way", "release_date": "1969-07-30"},
            ]
        }
        result = json.loads(get_artist_albums("artist456"))
        assert result["artist_id"] == "artist456"
        assert len(result["albums"]) == 2
        assert result["albums"][0]["album_id"] == "alb1"
        assert result["albums"][0]["release_year"] == "1970"

    def test_returns_error_on_api_failure(self, mock_spotify_client):
        mock_spotify_client.get_artist_albums.side_effect = SpotifyAPIError("get_artist_albums", 500)
        result = json.loads(get_artist_albums("artist456"))
        assert "error" in result


# ---------------------------------------------------------------------------
# search_artists_by_genre
# ---------------------------------------------------------------------------


class TestSearchArtistsByGenre:
    def test_returns_artist_list(self, mock_spotify_client):
        mock_spotify_client.search_artist.return_value = {
            "artists": {
                "items": [
                    {"id": "a1", "name": "Coltrane", "genres": ["jazz"]},
                    {"id": "a2", "name": "Bill Evans", "genres": ["jazz", "piano jazz"]},
                ]
            }
        }
        result = json.loads(search_artists_by_genre("jazz"))
        assert result["genre"] == "jazz"
        assert len(result["artists"]) == 2
        assert result["artists"][0]["artist_id"] == "a1"

    def test_returns_error_on_api_failure(self, mock_spotify_client):
        mock_spotify_client.search_artist.side_effect = SpotifyAPIError("search_artist", 429)
        result = json.loads(search_artists_by_genre("jazz"))
        assert "error" in result


# ---------------------------------------------------------------------------
# search_playlists_by_keyword
# ---------------------------------------------------------------------------


class TestSearchPlaylistsByKeyword:
    def test_returns_names_and_descriptions_only(self, mock_spotify_client):
        mock_spotify_client.search_playlists.return_value = {
            "playlists": {
                "items": [
                    {"id": "pl1", "name": "Jazz Essentials", "description": "Classic jazz"},
                    {"id": "pl2", "name": "Late Night Jazz", "description": "Mellow vibes"},
                ]
            }
        }
        result = json.loads(search_playlists_by_keyword("Miles Davis"))
        assert result["query"] == "Miles Davis"
        assert len(result["playlists"]) == 2
        # Must NOT include track lists or playlist IDs
        for pl in result["playlists"]:
            assert "id" not in pl
            assert "name" in pl
            assert "description" in pl

    def test_handles_null_items_in_response(self, mock_spotify_client):
        """Spotify can return null items in playlist search results."""
        mock_spotify_client.search_playlists.return_value = {
            "playlists": {"items": [None, {"id": "pl1", "name": "Jazz", "description": ""}]}
        }
        result = json.loads(search_playlists_by_keyword("jazz"))
        # Null items should be filtered out
        assert len(result["playlists"]) == 1

    def test_returns_error_on_api_failure(self, mock_spotify_client):
        mock_spotify_client.search_playlists.side_effect = SpotifyAPIError("search_playlists", 503)
        result = json.loads(search_playlists_by_keyword("test"))
        assert "error" in result


# ---------------------------------------------------------------------------
# get_album_metadata
# ---------------------------------------------------------------------------


class TestGetAlbumMetadata:
    def test_returns_all_four_display_fields(self, mock_spotify_client):
        mock_spotify_client.get_album.return_value = {
            "id": "alb1",
            "name": "Kind of Blue",
            "release_date": "1959-08-17",
            "images": [
                {"url": "https://example.com/large.jpg", "height": 640, "width": 640},
                {"url": "https://example.com/small.jpg", "height": 64, "width": 64},
            ],
            "artists": [{"id": "artist456", "name": "Miles Davis"}],
        }
        result = json.loads(get_album_metadata("alb1"))
        assert result["title"] == "Kind of Blue"
        assert result["artist"] == "Miles Davis"
        assert result["release_year"] == "1959"
        assert result["album_art_url"] == "https://example.com/large.jpg"

    def test_all_fields_are_non_empty_strings(self, mock_spotify_client):
        mock_spotify_client.get_album.return_value = {
            "id": "alb1",
            "name": "Test Album",
            "release_date": "2000-01-01",
            "images": [{"url": "https://example.com/art.jpg", "height": 300, "width": 300}],
            "artists": [{"id": "a1", "name": "Test Artist"}],
        }
        result = json.loads(get_album_metadata("alb1"))
        for field in ("title", "artist", "release_year", "album_art_url"):
            assert isinstance(result[field], str)
            assert len(result[field]) > 0

    def test_returns_error_on_api_failure(self, mock_spotify_client):
        mock_spotify_client.get_album.side_effect = SpotifyAPIError("get_album", 404)
        result = json.loads(get_album_metadata("bad_id"))
        # On failure, returns a partial result with fetch_error so the agent
        # can still include the album rather than stopping to ask questions
        assert "fetch_error" in result
        assert result["album_id"] == "bad_id"
        assert result["title"] == "Unknown Album"
