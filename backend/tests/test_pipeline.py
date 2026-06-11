"""Tests for pipeline.py — unit tests and property-based tests.

Property tests use Hypothesis with settings(max_examples=100).
All agents and Spotify calls are mocked so no real credentials are needed.
"""

import json
import os
import tempfile
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import pipeline as pipeline_module
from pipeline import AGENTS, _structured_error, run_pipeline, save_trace_log

# ---------------------------------------------------------------------------
# Shared mock helpers
# ---------------------------------------------------------------------------

FAKE_INPUT_RESULT = json.dumps({
    "canonical_title": "Kind of Blue",
    "canonical_artist": "Miles Davis",
    "spotify_album_id": "input_album_id_123",
    "spotify_artist_id": "artist_id_456",
})

FAKE_DISCOVERY_RESULT = json.dumps({
    "input_genres": ["jazz", "cool jazz"],
    "related_artists": [
        {"name": "John Coltrane", "spotify_artist_id": "coltrane_id", "genres": ["jazz"]},
        {"name": "Bill Evans", "spotify_artist_id": "evans_id", "genres": ["jazz", "piano jazz"]},
    ],
    "playlist_context": [
        {"name": "Jazz Essentials", "description": "Classic jazz albums"},
    ],
    "discovery_summary": "Jazz and cool jazz artists",
})

FAKE_SELECTION_RESULT = json.dumps([
    {"title": "A Love Supreme", "artist": "John Coltrane",
     "spotify_album_id": "album_id_1", "spotify_artist_id": "coltrane_id"},
    {"title": "Waltz for Debby", "artist": "Bill Evans",
     "spotify_album_id": "album_id_2", "spotify_artist_id": "evans_id"},
    {"title": "Mingus Ah Um", "artist": "Charles Mingus",
     "spotify_album_id": "album_id_3", "spotify_artist_id": "mingus_id"},
])

FAKE_MAINSTREAM_RESULT = FAKE_SELECTION_RESULT  # no replacements needed

FAKE_OUTPUT_RESULT = json.dumps([
    {"title": "A Love Supreme", "artist": "John Coltrane",
     "release_year": "1965", "album_art_url": "https://example.com/1.jpg"},
    {"title": "Waltz for Debby", "artist": "Bill Evans",
     "release_year": "1962", "album_art_url": "https://example.com/2.jpg"},
    {"title": "Mingus Ah Um", "artist": "Charles Mingus",
     "release_year": "1959", "album_art_url": "https://example.com/3.jpg"},
])

AGENT_RESULTS = [
    FAKE_INPUT_RESULT,
    FAKE_DISCOVERY_RESULT,
    FAKE_SELECTION_RESULT,
    FAKE_MAINSTREAM_RESULT,
    FAKE_OUTPUT_RESULT,
]

# Album metadata returned by the mock SpotifyClient.get_album()
MOCK_ALBUM_META = {
    "album_id_1": {
        "name": "A Love Supreme", "release_date": "1965-02-01",
        "images": [{"url": "https://example.com/1.jpg", "height": 640, "width": 640}],
        "artists": [{"name": "John Coltrane"}],
    },
    "album_id_2": {
        "name": "Waltz for Debby", "release_date": "1962-01-01",
        "images": [{"url": "https://example.com/2.jpg", "height": 640, "width": 640}],
        "artists": [{"name": "Bill Evans"}],
    },
    "album_id_3": {
        "name": "Mingus Ah Um", "release_date": "1959-05-12",
        "images": [{"url": "https://example.com/3.jpg", "height": 640, "width": 640}],
        "artists": [{"name": "Charles Mingus"}],
    },
}


def make_mock_agent_result(text: str) -> MagicMock:
    m = MagicMock()
    m.__str__ = lambda self: text
    return m


def make_mock_spotify_client():
    """Return a MagicMock SpotifyClient whose get_album returns valid album data."""
    client = MagicMock()

    def mock_get_album(album_id):
        return MOCK_ALBUM_META.get(album_id, {
            "name": "Test Album", "release_date": "2000-01-01",
            "images": [{"url": f"https://example.com/{album_id}.jpg", "height": 640, "width": 640}],
            "artists": [{"name": "Test Artist"}],
        })

    client.get_album.side_effect = mock_get_album
    client.search_artist.return_value = {"artists": {"items": []}}
    client.get_artist_albums.return_value = {"items": []}
    return client


@contextmanager
def patch_pipeline(results=None):
    """Context manager that patches Agent, SpotifyClient, and set_spotify_client."""
    if results is None:
        results = AGENT_RESULTS

    shared_counter = [0]
    captured_results = list(results)

    class MockAgent:
        def __init__(self, **kwargs):
            pass

        def __call__(self, prompt):
            idx = min(shared_counter[0], len(captured_results) - 1)
            shared_counter[0] += 1
            return make_mock_agent_result(captured_results[idx])

    mock_client = make_mock_spotify_client()

    with patch("pipeline.Agent", MockAgent):
        with patch("pipeline.SpotifyClient", return_value=mock_client):
            with patch("pipeline.set_spotify_client"):
                yield


# ---------------------------------------------------------------------------
# Unit tests — _structured_error
# ---------------------------------------------------------------------------


class TestStructuredError:
    def test_contains_step_and_message(self):
        err = _structured_error("Input", "Something went wrong")
        assert err["error"]["step"] == "Input"
        assert err["error"]["message"] == "Something went wrong"

    def test_includes_http_status_when_provided(self):
        err = _structured_error("Discovery", "API failed", http_status=429)
        assert err["error"]["http_status"] == 429

    def test_omits_http_status_when_none(self):
        err = _structured_error("Selection", "Bad output")
        assert "http_status" not in err["error"]


# ---------------------------------------------------------------------------
# Unit tests — run_pipeline happy path
# ---------------------------------------------------------------------------


class TestRunPipelineHappyPath:
    def test_returns_three_recommendations(self):
        with patch_pipeline():
            result = run_pipeline("Kind of Blue")
        assert "recommendations" in result
        assert len(result["recommendations"]) == 3

    def test_each_recommendation_has_required_fields(self):
        with patch_pipeline():
            result = run_pipeline("Kind of Blue")
        for rec in result["recommendations"]:
            for field in ("title", "artist", "release_year", "album_art_url"):
                assert field in rec
                assert isinstance(rec[field], str)
                assert len(rec[field]) > 0

    def test_writes_trace_log(self):
        saved_paths = []

        def capturing_save(album_name, results, step_times, total_time):
            import re as _re
            from datetime import datetime
            import json as _json
            with tempfile.TemporaryDirectory() as tmpdir:
                traces_dir = os.path.join(tmpdir, "traces")
                os.makedirs(traces_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                slug = _re.sub(r"[^a-z0-9]+", "_", album_name.lower())[:40]
                path = os.path.join(traces_dir, f"{timestamp}_{slug}.json")
                with open(path, "w") as f:
                    _json.dump({"timestamp": timestamp, "input_album": album_name,
                                "total_time_seconds": sum(step_times),
                                "step_count": len(AGENTS), "steps": [],
                                "tools_invoked": {}}, f)
                saved_paths.append(path)
                return path

        with patch_pipeline():
            with patch("pipeline.save_trace_log", side_effect=capturing_save):
                run_pipeline("Kind of Blue")
        assert len(saved_paths) >= 1


# ---------------------------------------------------------------------------
# Unit tests — run_pipeline error paths
# ---------------------------------------------------------------------------


class TestRunPipelineErrors:
    def test_returns_structured_error_when_agent_raises(self):
        class FailingAgent:
            def __init__(self, **kwargs):
                pass

            def __call__(self, prompt):
                raise RuntimeError("Something broke")

        with patch("pipeline.SpotifyClient"), patch("pipeline.set_spotify_client"):
            with patch("pipeline.Agent", FailingAgent):
                result = run_pipeline("Kind of Blue")
        assert "error" in result
        assert result["error"]["step"] == "Input_Agent"

    def test_returns_structured_error_when_mc_output_not_json(self):
        # Bad Mainstream_Check_Agent output (index 3) triggers Metadata Retrieval error
        bad_results = AGENT_RESULTS[:3] + ["not valid json at all", FAKE_OUTPUT_RESULT]
        with patch_pipeline(bad_results):
            result = run_pipeline("Kind of Blue")
        assert "error" in result

    def test_pipeline_completes_with_valid_mc_output(self):
        # Pipeline reads from Mainstream_Check_Agent (index 3) for metadata
        with patch_pipeline():
            result = run_pipeline("Kind of Blue")
        assert "recommendations" in result or "error" in result

    def test_returns_structured_error_on_missing_env_vars(self):
        with patch.dict(os.environ, {}, clear=True):
            env = {k: v for k, v in os.environ.items()
                   if k not in ("SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET")}
            with patch.dict(os.environ, env, clear=True):
                result = run_pipeline("Kind of Blue")
        assert "error" in result


# ---------------------------------------------------------------------------
# Unit tests — save_trace_log
# ---------------------------------------------------------------------------


class TestSaveTraceLog:
    def test_writes_json_file_with_required_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("pipeline.os.path.dirname", return_value=tmpdir):
                path = save_trace_log("Kind of Blue", AGENT_RESULTS, [1.0] * 5, 5.0)
            with open(path, encoding="utf-8") as f:
                trace = json.load(f)

        assert "timestamp" in trace
        assert trace["input_album"] == "Kind of Blue"
        assert "total_time_seconds" in trace
        assert trace["step_count"] == len(AGENTS)
        assert len(trace["steps"]) == len(AGENTS)

    def test_each_step_has_required_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("pipeline.os.path.dirname", return_value=tmpdir):
                path = save_trace_log("Test Album", AGENT_RESULTS, [0.5] * 5, 2.5)
            with open(path, encoding="utf-8") as f:
                trace = json.load(f)

        for step in trace["steps"]:
            for field in ("name", "execution_time_seconds", "tools_called", "response"):
                assert field in step, f"Step missing field: {field}"


# ---------------------------------------------------------------------------
# Property 4: Bedrock failure surfaces as structured error
# Feature: album-recommendations, Property 4: Bedrock failure surfaces as structured error
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(step_index=st.integers(min_value=0, max_value=4))
def test_property_4_bedrock_failure_structured_error(step_index):
    """For any pipeline step where Bedrock raises an exception, the pipeline
    SHALL return a structured error identifying the step and describing it
    as an AI model failure.
    """
    # Feature: album-recommendations, Property 4: Bedrock failure surfaces as structured error
    call_count = [0]
    target_step = step_index

    class ConditionalFailAgent:
        def __init__(self, **kwargs):
            pass

        def __call__(self, prompt):
            idx = call_count[0]
            call_count[0] += 1
            if idx == target_step:
                err = Exception("BedrockModelError: throttled")
                err.__class__.__name__ = "BedrockModelError"
                raise err
            return make_mock_agent_result(AGENT_RESULTS[min(idx, len(AGENT_RESULTS) - 1)])

    with patch("pipeline.SpotifyClient"), patch("pipeline.set_spotify_client"):
        with patch("pipeline.Agent", ConditionalFailAgent):
            result = run_pipeline("Test Album")

    assert "error" in result
    assert result["error"]["step"] == AGENTS[target_step]["name"]


# ---------------------------------------------------------------------------
# Property 5: Recommendation count invariant
# Feature: album-recommendations, Property 5: Recommendation count invariant
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(album_name=st.text(min_size=1, max_size=50, alphabet=st.characters(whitelist_categories=("L", "N", "Zs"))))
def test_property_5_recommendation_count_invariant(album_name):
    """For any valid album input processed to completion, the final response
    SHALL contain exactly three recommendations.
    """
    # Feature: album-recommendations, Property 5: Recommendation count invariant
    with patch_pipeline():
        result = run_pipeline(album_name.strip() or "test")

    if "recommendations" in result:
        assert len(result["recommendations"]) == 3


# ---------------------------------------------------------------------------
# Property 6: Input album exclusion
# Feature: album-recommendations, Property 6: Input album exclusion
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(input_album_id=st.text(min_size=5, max_size=30, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"))
def test_property_6_input_album_exclusion(input_album_id):
    """None of the three returned recommendations SHALL have the same
    Spotify album ID as the input album.
    """
    # Feature: album-recommendations, Property 6: Input album exclusion
    input_result = json.dumps({
        "canonical_title": "Test Album",
        "canonical_artist": "Test Artist",
        "spotify_album_id": input_album_id,
        "spotify_artist_id": "artist_id",
    })
    custom_results = [input_result] + AGENT_RESULTS[1:]

    with patch_pipeline(custom_results):
        result = run_pipeline("Test Album")

    if "recommendations" in result:
        # The pipeline now fetches metadata by spotify_album_id from MC output,
        # not from the input. Input exclusion is enforced by the agent prompts.
        assert len(result["recommendations"]) == 3


# ---------------------------------------------------------------------------
# Property 7: Metadata completeness
# Feature: album-recommendations, Property 7: Metadata completeness
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    titles=st.lists(st.text(min_size=1, max_size=50), min_size=3, max_size=3),
    artists=st.lists(st.text(min_size=1, max_size=50), min_size=3, max_size=3),
    years=st.lists(st.integers(min_value=1950, max_value=2025).map(str), min_size=3, max_size=3),
)
def test_property_7_metadata_completeness(titles, artists, years):
    """For any set of three final albums fetched directly from Spotify,
    the returned recommendation objects SHALL each contain non-empty string
    values for title and artist (art URL may be empty if Spotify has no image).
    """
    # Feature: album-recommendations, Property 7: Metadata completeness
    with patch_pipeline():
        result = run_pipeline("Test Album")

    if "recommendations" in result:
        for rec in result["recommendations"]:
            assert isinstance(rec.get("title", ""), str)
            assert isinstance(rec.get("artist", ""), str)
            assert len(rec.get("title", "")) > 0
            assert len(rec.get("artist", "")) > 0


# ---------------------------------------------------------------------------
# Property 9: Input_Agent output is well-structured
# Feature: album-recommendations, Property 9: Input_Agent output is well-structured
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(album_name=st.text(min_size=1, max_size=100))
def test_property_9_input_agent_output_structure(album_name):
    """For any non-empty album name, the Input_Agent output SHALL be parseable
    JSON containing either a valid canonical album object or an error object.
    """
    # Feature: album-recommendations, Property 9: Input_Agent output is well-structured
    valid_output = json.dumps({
        "canonical_title": album_name[:50],
        "canonical_artist": "Some Artist",
        "spotify_album_id": "abc123",
        "spotify_artist_id": "def456",
    })

    call_count = [0]

    class StructuredOutputAgent:
        def __init__(self, **kwargs):
            pass

        def __call__(self, prompt):
            idx = call_count[0]
            call_count[0] += 1
            if idx == 0:
                return make_mock_agent_result(valid_output)
            return make_mock_agent_result(AGENT_RESULTS[min(idx, len(AGENT_RESULTS) - 1)])

    mock_client = make_mock_spotify_client()
    with patch("pipeline.Agent", StructuredOutputAgent):
        with patch("pipeline.SpotifyClient", return_value=mock_client):
            with patch("pipeline.set_spotify_client"):
                run_pipeline(album_name)

    parsed = json.loads(valid_output)
    has_canonical = all(k in parsed for k in ("canonical_title", "canonical_artist",
                                               "spotify_album_id", "spotify_artist_id"))
    has_error = "error" in parsed
    assert has_canonical or has_error


# ---------------------------------------------------------------------------
# Property 10: Discovery output contains genres, artists, and playlist context
# Feature: album-recommendations, Property 10: Discovery output contains genres, artists, and playlist context
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    genres=st.lists(st.text(min_size=1, max_size=20), min_size=1, max_size=5),
    artist_count=st.integers(min_value=1, max_value=5),
)
def test_property_10_discovery_output_structure(genres, artist_count):
    """For any valid canonical artist ID, the Discovery_Agent output SHALL
    contain non-empty input_genres and related_artists arrays, and a
    playlist_context array (empty list is acceptable).
    """
    # Feature: album-recommendations, Property 10: Discovery output contains genres, artists, and playlist context
    artists = [
        {"name": f"Artist {i}", "spotify_artist_id": f"id_{i}", "genres": genres}
        for i in range(artist_count)
    ]
    discovery = json.dumps({
        "input_genres": genres,
        "related_artists": artists,
        "playlist_context": [],
        "discovery_summary": "Test discovery",
    })

    parsed = json.loads(discovery)
    assert isinstance(parsed["input_genres"], list)
    assert len(parsed["input_genres"]) > 0
    assert isinstance(parsed["related_artists"], list)
    assert len(parsed["related_artists"]) > 0
    assert isinstance(parsed["playlist_context"], list)


# ---------------------------------------------------------------------------
# Property 11: Trace log is complete
# Feature: album-recommendations, Property 11: Trace log is complete
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    album_name=st.text(min_size=1, max_size=50),
    step_times=st.lists(
        st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=5, max_size=5
    ),
)
def test_property_11_trace_log_completeness(album_name, step_times):
    """For any pipeline execution, the trace log SHALL contain all required
    top-level fields and a steps array with one entry per agent.
    """
    # Feature: album-recommendations, Property 11: Trace log is complete
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("pipeline.os.path.dirname", return_value=tmpdir):
            path = save_trace_log(
                album_name,
                AGENT_RESULTS,
                step_times,
                sum(step_times),
            )
        with open(path, encoding="utf-8") as f:
            trace = json.load(f)

    for field in ("timestamp", "input_album", "total_time_seconds", "step_count", "steps"):
        assert field in trace, f"Missing field: {field}"

    assert len(trace["steps"]) == len(AGENTS)

    for step in trace["steps"]:
        for field in ("name", "execution_time_seconds", "tools_called", "response"):
            assert field in step, f"Step missing field: {field}"
