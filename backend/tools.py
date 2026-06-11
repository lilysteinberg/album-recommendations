"""Strands @tool-decorated functions for the album recommendations pipeline.

Each tool wraps a SpotifyClient method and returns a JSON string so that
Strands agents can parse and pass structured data between pipeline steps.

Note: the Spotify API no longer returns a `popularity` field for artists
(removed February 2026). No tool in this module exposes that field.
"""

import json

from strands import tool

from spotify_client import SpotifyAPIError, SpotifyClient

# Module-level client instance shared across all tools in a pipeline run.
# Replaced per-run by pipeline.py via set_spotify_client().
_client: SpotifyClient | None = None


def set_spotify_client(client: SpotifyClient) -> None:
    """Inject the SpotifyClient instance used by all tools.

    Called once at the start of each pipeline run so that credentials are
    never hard-coded in this module.
    """
    global _client
    _client = client


def _get_client() -> SpotifyClient:
    if _client is None:
        raise RuntimeError(
            "SpotifyClient not initialised. Call set_spotify_client() before running the pipeline."
        )
    return _client


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def search_album_on_spotify(query: str) -> str:
    """Search Spotify for an album by name or partial name.

    Returns a JSON string with the best-match album's Spotify ID and its
    primary artist's Spotify ID, plus the album name and artist name for
    confirmation.

    Args:
        query: Album name (may include artist name for disambiguation).

    Returns:
        JSON string: {"album_id": str, "artist_id": str,
                      "album_name": str, "artist_name": str}
        or {"error": str} if no match is found.
    """
    try:
        data = _get_client().search_album(query, limit=5)
        items = data.get("albums", {}).get("items", [])
        if not items:
            return json.dumps({"error": f"No albums found for query: {query!r}"})
        best = items[0]
        artist = best["artists"][0] if best.get("artists") else {}
        return json.dumps({
            "album_id": best["id"],
            "artist_id": artist.get("id", ""),
            "album_name": best["name"],
            "artist_name": artist.get("name", ""),
        })
    except SpotifyAPIError as exc:
        return json.dumps({
            "error": f"Spotify API error in search_album_on_spotify: {exc.message}",
            "status_code": exc.status_code,
        })


@tool
def get_artist_info(artist_id: str) -> str:
    """Fetch genre information for a Spotify artist.

    Note: the Spotify API no longer returns a popularity score (removed
    February 2026). Only genres are returned.

    Args:
        artist_id: Spotify artist ID.

    Returns:
        JSON string: {"artist_id": str, "name": str, "genres": [str]}
        or {"error": str} on failure.
    """
    try:
        data = _get_client().get_artist(artist_id)
        return json.dumps({
            "artist_id": data.get("id", artist_id),
            "name": data.get("name", ""),
            "genres": data.get("genres", []),
        })
    except SpotifyAPIError as exc:
        return json.dumps({
            "error": f"Spotify API error in get_artist_info: {exc.message}",
            "status_code": exc.status_code,
        })


@tool
def get_artist_albums(artist_id: str) -> str:
    """Fetch the discography of a Spotify artist (studio albums only).

    Args:
        artist_id: Spotify artist ID.

    Returns:
        JSON string: {"artist_id": str, "albums": [{"album_id": str,
                      "name": str, "release_year": str}]}
        or {"error": str} on failure.
    """
    try:
        data = _get_client().get_artist_albums(artist_id, include_groups="album", limit=10)
        albums = []
        for item in data.get("items", []):
            release_date = item.get("release_date", "")
            release_year = release_date[:4] if release_date else ""
            albums.append({
                "album_id": item["id"],
                "name": item["name"],
                "release_year": release_year,
            })
        return json.dumps({"artist_id": artist_id, "albums": albums})
    except SpotifyAPIError as exc:
        return json.dumps({
            "error": f"Spotify API error in get_artist_albums: {exc.message}",
            "status_code": exc.status_code,
        })


@tool
def search_artists_by_genre(genre: str) -> str:
    """Search Spotify for artists associated with a given genre.

    Args:
        genre: Genre string (e.g. "jazz", "indie rock").

    Returns:
        JSON string: {"genre": str, "artists": [{"artist_id": str,
                      "name": str, "genres": [str]}]}
        or {"error": str} on failure.
    """
    try:
        data = _get_client().search_artist(f"genre:{genre}", limit=5)
        artists = []
        for item in data.get("artists", {}).get("items", []):
            artists.append({
                "artist_id": item["id"],
                "name": item["name"],
                "genres": item.get("genres", []),
            })
        return json.dumps({"genre": genre, "artists": artists})
    except SpotifyAPIError as exc:
        return json.dumps({
            "error": f"Spotify API error in search_artists_by_genre: {exc.message}",
            "status_code": exc.status_code,
        })


@tool
def search_playlists_by_keyword(query: str) -> str:
    """Search Spotify for public playlists matching a keyword.

    Returns playlist names and descriptions only. Full track lists are not
    accessible under the Client Credentials flow (Spotify February 2026
    API changes). The names and descriptions serve as soft contextual
    signals about how listeners categorise this music.

    Args:
        query: Search keyword (e.g. artist name, album name, genre).

    Returns:
        JSON string: {"query": str, "playlists": [{"name": str,
                      "description": str}]}
        or {"error": str} on failure.
    """
    try:
        data = _get_client().search_playlists(query, limit=10)
        playlists = []
        for item in data.get("playlists", {}).get("items", []):
            if item:  # items can be null in Spotify responses
                playlists.append({
                    "name": item.get("name", ""),
                    "description": item.get("description", ""),
                })
        return json.dumps({"query": query, "playlists": playlists})
    except SpotifyAPIError as exc:
        return json.dumps({
            "error": f"Spotify API error in search_playlists_by_keyword: {exc.message}",
            "status_code": exc.status_code,
        })


@tool
def get_album_metadata(album_id: str) -> str:
    """Fetch display metadata for a Spotify album.

    Args:
        album_id: Spotify album ID.

    Returns:
        JSON string: {"album_id": str, "title": str, "artist": str,
                      "release_year": str, "album_art_url": str}
        or {"error": str} on failure.
    """
    try:
        data = _get_client().get_album(album_id)
        images = data.get("images", [])
        # Prefer the largest image (first in list) for display
        album_art_url = images[0]["url"] if images else ""
        artist_name = data["artists"][0]["name"] if data.get("artists") else ""
        release_date = data.get("release_date", "")
        release_year = release_date[:4] if release_date else ""
        return json.dumps({
            "album_id": album_id,
            "title": data.get("name", ""),
            "artist": artist_name,
            "release_year": release_year,
            "album_art_url": album_art_url,
        })
    except SpotifyAPIError as exc:
        # Return a partial result so the agent can still include this album.
        # The title and artist are unknown at this point, but returning an
        # error object causes the agent to stop and ask questions instead of
        # completing the full list of three albums.
        return json.dumps({
            "album_id": album_id,
            "title": "Unknown Album",
            "artist": "Unknown Artist",
            "release_year": "",
            "album_art_url": "",
            "fetch_error": f"Spotify API error {exc.status_code}: {exc.message}",
        })
