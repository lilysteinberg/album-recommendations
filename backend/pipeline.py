"""Album Recommendations — 5-agent sequential pipeline.

Modeled after generative-ai-learning/Multi-Agent/workflow/run_workflow.py.

Pipeline:
  1. Input_Agent       (Haiku)  — normalize album input, resolve to Spotify ID
  2. Discovery_Agent   (Haiku)  — find related genres, artists, playlist context
  3. Selection_Agent   (Sonnet) — select 3 candidate albums
  4. Mainstream_Check_Agent (Sonnet) — replace any too-mainstream picks
  5. Output_Agent      (Haiku)  — fetch final metadata for display

Run standalone:
  python pipeline.py "Kind of Blue"
"""

import json
import os
import re
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

# Load .env from the project root (one level above backend/)
_env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(dotenv_path=_env_path)

from strands import Agent
from strands.models.bedrock import BedrockModel

from spotify_client import SpotifyClient
from tools import (
    get_album_metadata,
    get_artist_albums,
    get_artist_info,
    search_album_on_spotify,
    search_artists_by_genre,
    search_playlists_by_keyword,
    set_spotify_client,
)

# ── Terminal colour helpers (mirrors run_workflow.py) ───────────────────────

GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
DIM = "\033[2m"
BOLD = "\033[1m"
ITALIC = "\033[3m"
RESET = "\033[0m"
INDENT = "    "

TOOL_LOG: dict[str, list[str]] = {}


# ── Callback handler ────────────────────────────────────────────────────────


class WorkflowCallbackHandler:
    """Streams agent reasoning, tool calls, and responses to the terminal."""

    def __init__(self, step_name: str = "") -> None:
        self.tool_count = 0
        self.tool_names: list[str] = []
        self._in_reasoning = False
        self._in_text = False
        self.step_name = step_name

    def __call__(self, **kwargs) -> None:
        reasoning_text = kwargs.get("reasoningText", "")
        data = kwargs.get("data", "")
        complete = kwargs.get("complete", False)
        event = kwargs.get("event", {})

        tool_use = event.get("contentBlockStart", {}).get("start", {}).get("toolUse")

        if reasoning_text:
            if not self._in_reasoning:
                print(f"\n{INDENT}{DIM}{ITALIC}Thinking: ", end="", flush=True)
                self._in_reasoning = True
            print(f"{DIM}{ITALIC}{reasoning_text}{RESET}", end="", flush=True)

        if tool_use:
            if self._in_reasoning:
                print(RESET)
                self._in_reasoning = False
            if self._in_text:
                print()
                self._in_text = False
            name = tool_use["name"]
            self.tool_count += 1
            self.tool_names.append(name)
            if self.step_name:
                TOOL_LOG.setdefault(self.step_name, []).append(name)
            print(f"{INDENT}{MAGENTA}  ↳ Tool #{self.tool_count}: {name}{RESET}", flush=True)

        if data:
            if self._in_reasoning:
                print(RESET)
                self._in_reasoning = False
            if not self._in_text:
                print(f"{INDENT}{DIM}", end="", flush=True)
                self._in_text = True
            print(data, end="", flush=True)

        if complete:
            if self._in_reasoning:
                print(RESET)
                self._in_reasoning = False
            if self._in_text:
                print(RESET)
                self._in_text = False


# ── Models ──────────────────────────────────────────────────────────────────

haiku = BedrockModel(
    model_id="us.anthropic.claude-3-haiku-20240307-v1:0",
    max_tokens=2048,
)

sonnet = BedrockModel(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    max_tokens=4096,
)


# ── Agent definitions ───────────────────────────────────────────────────────

AGENTS = [
    {
        "name": "Input_Agent",
        "description": "Normalize album input → resolve to canonical Spotify album/artist IDs",
        "model": haiku,
        "tools": [search_album_on_spotify],
        "system_prompt": (
            "You are a music data specialist. The user has typed an album name that may contain "
            "typos or be ambiguous. Use search_album_on_spotify to find the best match on Spotify.\n\n"
            "Steps:\n"
            "1. Call search_album_on_spotify with the raw input.\n"
            "2. If a confident match is found, return ONLY a JSON object:\n"
            '   {"canonical_title": "<title>", "canonical_artist": "<artist>", '
            '"spotify_album_id": "<id>", "spotify_artist_id": "<id>"}\n'
            "3. If no confident match is found, return ONLY:\n"
            '   {"error": "Could not resolve album: <reason>"}\n'
            "Return only the JSON object — no extra text."
        ),
    },
    {
        "name": "Discovery_Agent",
        "description": "Find related genres, artists, and playlist context via Spotify",
        "model": haiku,
        "tools": [get_artist_info, get_artist_albums, search_artists_by_genre, search_playlists_by_keyword],
        "system_prompt": (
            "You are a music discovery specialist. Given a canonical artist and their Spotify ID, "
            "discover related music using only non-deprecated Spotify endpoints.\n\n"
            "Steps:\n"
            "1. Call get_artist_info with the spotify_artist_id to retrieve genres.\n"
            "2. Pick the TWO most relevant genres and call search_artists_by_genre once for each "
            "(maximum 2 calls total). Collect up to 5 related artists total.\n"
            "3. Call search_playlists_by_keyword ONCE with the artist name to find public "
            "playlists. Note: only playlist names and descriptions are available — "
            "no track lists. Use them as soft contextual signals.\n"
            "4. Return ONLY a JSON object:\n"
            '   {"input_genres": ["<genre>", ...], '
            '"related_artists": [{"name": "<name>", "spotify_artist_id": "<id>", "genres": ["<genre>"]}, ...], '
            '"playlist_context": [{"name": "<name>", "description": "<desc>"}, ...], '
            '"discovery_summary": "<brief summary>"}\n'
            "Keep the JSON compact. Return only the JSON object — no extra text."
        ),
    },
    {
        "name": "Selection_Agent",
        "description": "Select 3 candidate album recommendations from discovery data",
        "model": sonnet,
        "tools": [get_artist_albums],
        "system_prompt": (
            "You are a music curator. Given discovery data (genres, related artists, and playlist "
            "context), select exactly three albums to recommend.\n\n"
            "Steps:\n"
            "1. Review the related artists and playlist context provided.\n"
            "2. For promising artists, call get_artist_albums to browse their discography.\n"
            "3. Choose three albums that are meaningfully connected to the input album's genre "
            "or artist. Do NOT recommend the input album itself.\n"
            "4. IMPORTANT: Each of the three albums MUST be by a DIFFERENT artist. "
            "Never include two albums by the same artist.\n"
            "5. Return ONLY a JSON array of exactly three objects:\n"
            '   [{"title": "<title>", "artist": "<artist>", '
            '"spotify_album_id": "<id>", "spotify_artist_id": "<id>"}, ...]\n'
            "Return only the JSON array — no extra text."
        ),
    },
    {
        "name": "Mainstream_Check_Agent",
        "description": "Evaluate candidates for mainstream status; replace any that are too mainstream",
        "model": sonnet,
        "tools": [get_artist_info, get_artist_albums],
        "system_prompt": (
            "You are a music discovery curator focused on surfacing lesser-known gems. "
            "Evaluate each of the three candidate albums for mainstream status.\n\n"
            "An album is too mainstream if it is among the most commercially dominant releases "
            "widely known to general audiences (e.g., a multi-decade bestseller or ubiquitous "
            "pop crossover hit) such that recommending it would not serve the spirit of music "
            "discovery. Note: the Spotify API no longer provides a numeric popularity score — "
            "rely on your own knowledge of the music landscape.\n\n"
            "Steps:\n"
            "1. Evaluate each candidate album against the mainstream threshold.\n"
            "2. For any too-mainstream album, use get_artist_info and get_artist_albums to find "
            "an alternative from the same genre space that is less widely known.\n"
            "3. IMPORTANT: The final three albums MUST each be by a DIFFERENT artist. "
            "If a replacement would result in two albums by the same artist, choose a "
            "different replacement from a different artist entirely.\n"
            "4. Return ONLY a JSON array of exactly three final albums in the same format:\n"
            '   [{"title": "<title>", "artist": "<artist>", '
            '"spotify_album_id": "<id>", "spotify_artist_id": "<id>"}, ...]\n'
            "Return only the JSON array — no extra text."
        ),
    },
    {
        "name": "Output_Agent",
        "description": "Fetch final album metadata (art, title, artist, year) for display",
        "model": haiku,
        "tools": [get_album_metadata],
        "system_prompt": (
            "You are a data retrieval specialist. For each of the three final albums, "
            "call get_album_metadata with the spotify_album_id to retrieve display metadata.\n\n"
            "Rules:\n"
            "- Call get_album_metadata for ALL three albums, even if one fails.\n"
            "- If a tool call returns a fetch_error field, use whatever data is available "
            "(title, artist from the input context if needed) and set album_art_url to ''.\n"
            "- NEVER ask questions or request more information. Always produce the final array.\n"
            "- Your entire response must be a raw JSON array — no markdown, no prose, "
            "no code fences, no explanation. Just the JSON array itself:\n"
            '   [{"title": "<title>", "artist": "<artist>", '
            '"release_year": "<year>", "album_art_url": "<url>"}, '
            '{"title": "...", "artist": "...", "release_year": "...", "album_art_url": "..."}, '
            '{"title": "...", "artist": "...", "release_year": "...", "album_art_url": "..."}]\n'
            "Your entire response must be parseable by json.loads(). Nothing else."
        ),
    },
]


# ── Step helpers ────────────────────────────────────────────────────────────


def _step_start(num: int, total: int, name: str, description: str) -> None:
    print(f"\n  {YELLOW}▶ Step {num}/{total}: {name}{RESET}")
    print(f"  {DIM}  {description}{RESET}")


def _step_done(num: int, name: str, elapsed: float) -> None:
    print(f"\n  {GREEN}✓ Step {num}: {name} done{RESET} ({elapsed:.1f}s)\n")


def _structured_error(step: str, message: str, http_status: int | None = None) -> dict:
    err: dict = {"step": step, "message": message}
    if http_status is not None:
        err["http_status"] = http_status
    return {"error": err}


# ── Main pipeline ───────────────────────────────────────────────────────────


def run_pipeline(album_name: str) -> dict:
    """Run the full 5-agent recommendation pipeline.

    Args:
        album_name: Raw user input (album name, possibly with typos).

    Returns:
        On success: {"recommendations": [{"title", "artist", "release_year", "album_art_url"}, ...]}
        On failure: {"error": {"step": str, "message": str, "http_status": int | None}}
    """
    global TOOL_LOG
    TOOL_LOG = {}

    # Initialise Spotify client and inject into tools module
    try:
        spotify = SpotifyClient()
        set_spotify_client(spotify)
    except KeyError as exc:
        return _structured_error(
            "Input",
            f"Missing environment variable: {exc}. "
            "Ensure SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET are set.",
        )

    print(f"\n{GREEN}{'━' * 70}{RESET}")
    print(f"  {BOLD}Album Recommendations Pipeline{RESET}")
    print(f"{GREEN}{'━' * 70}{RESET}")
    print(f"  {DIM}Input: {album_name!r}{RESET}")
    print(f"  {DIM}Pipeline: Input → Discovery → Selection → Mainstream Check → Output{RESET}\n")

    step_times: list[float] = []
    results: list[str] = []

    # Build per-step prompts; later steps reference earlier results via {placeholders}
    prompts = [
        f'Normalize this album input and find it on Spotify: "{album_name}"',
        "Discover related artists, genres, and playlist context for: {input}",
        "Select three album recommendations based on this discovery data: {discovery}",
        (
            "Evaluate these three candidate albums for mainstream status and replace any that "
            "are too mainstream.\nDiscovery context: {discovery}\nCandidates: {candidates}"
        ),
        "Fetch metadata for these three final albums: {final_candidates}",
    ]

    step_names = [a["name"] for a in AGENTS]

    for i, agent_def in enumerate(AGENTS):
        step_num = i + 1
        _step_start(step_num, len(AGENTS), agent_def["name"], agent_def["description"])

        # Inject prior results into prompt
        prompt = prompts[i]
        if step_num == 2:
            prompt = prompt.format(input=results[0])
        elif step_num == 3:
            prompt = prompt.format(discovery=results[1])
        elif step_num == 4:
            prompt = prompt.format(discovery=results[1], candidates=results[2])
        elif step_num == 5:
            prompt = prompt.format(final_candidates=results[3])

        handler = WorkflowCallbackHandler(step_name=agent_def["name"])

        try:
            agent = Agent(
                model=agent_def["model"],
                tools=agent_def["tools"],
                system_prompt=agent_def["system_prompt"],
                callback_handler=handler,
            )
            t0 = time.time()
            result = agent(prompt)
            dt = time.time() - t0
        except Exception as exc:
            # Distinguish Bedrock model failures from other errors
            exc_str = str(exc)
            is_bedrock = any(
                kw in type(exc).__name__ or kw in exc_str
                for kw in ("Bedrock", "ModelError", "ThrottlingException", "ValidationException")
            )
            if is_bedrock:
                return _structured_error(
                    agent_def["name"],
                    f"AI model failure in {agent_def['name']}: {exc_str}",
                )
            return _structured_error(
                agent_def["name"],
                f"Pipeline error in {agent_def['name']}: {exc_str}",
            )

        result_str = str(result)

        # Check if the agent itself returned a structured error
        try:
            parsed = json.loads(result_str)
            if isinstance(parsed, dict) and "error" in parsed:
                return _structured_error(agent_def["name"], str(parsed["error"]))
        except (json.JSONDecodeError, ValueError):
            pass

        results.append(result_str)
        step_times.append(dt)
        _step_done(step_num, agent_def["name"], dt)

    # ── Fetch metadata directly from Spotify using verified album IDs ───────
    # The Mainstream_Check_Agent output contains spotify_album_ids from real
    # API calls (get_artist_albums). We call spotify.get_album() directly
    # rather than trusting the Output_Agent, which can hallucinate IDs/URLs.
    try:
        mc_raw = results[3].strip()
        mc_raw = re.sub(r"^```(?:json)?\s*", "", mc_raw)
        mc_raw = re.sub(r"\s*```$", "", mc_raw)
        # Extract the JSON array — find the outermost '[' ... ']'
        # The agent may include reasoning text before/after the JSON array
        start = mc_raw.find("[")
        end = mc_raw.rfind("]")
        if start != -1 and end != -1 and end > start:
            mc_raw = mc_raw[start:end + 1]
        final_candidates = json.loads(mc_raw)
        if not isinstance(final_candidates, list):
            raise ValueError("Mainstream_Check_Agent output is not a list")
    except (json.JSONDecodeError, ValueError) as exc:
        return _structured_error(
            "Metadata Retrieval",
            f"Could not parse Mainstream_Check_Agent output: {exc}",
        )

    recommendations = []
    for candidate in final_candidates[:3]:
        if not isinstance(candidate, dict):
            continue
        album_id = candidate.get("spotify_album_id", "")
        title    = candidate.get("title", "Unknown Album")
        artist   = candidate.get("artist", "Unknown Artist")
        art_url  = ""
        year     = ""

        if album_id:
            try:
                meta = spotify.get_album(album_id)
                images = meta.get("images", [])
                art_url = images[0]["url"] if images else ""
                rd = meta.get("release_date", "")
                year = rd[:4] if rd else ""
                # Use Spotify's canonical title/artist
                if meta.get("name"):
                    title = meta["name"]
                if meta.get("artists"):
                    artist = meta["artists"][0]["name"]
            except Exception:
                pass  # Keep model-provided title/artist, leave art empty

        if title and artist:
            recommendations.append({
                "title":         title,
                "artist":        artist,
                "release_year":  year,
                "album_art_url": art_url,
            })

    if len(recommendations) != 3:
        return _structured_error(
            "Metadata Retrieval",
            f"Could only retrieve metadata for {len(recommendations)} of 3 albums. "
            "Please try again.",
        )

    # ── Enforce unique-artist rule ──────────────────────────────────────────
    # If two recommendations share the same artist (case-insensitive),
    # drop the duplicate and replace it via a direct Spotify search.
    seen_artists: set[str] = set()
    deduped: list[dict] = []
    duplicates: list[dict] = []
    for rec in recommendations:
        key = rec["artist"].strip().lower()
        if key not in seen_artists:
            seen_artists.add(key)
            deduped.append(rec)
        else:
            duplicates.append(rec)

    if duplicates:
        try:
            genres: list[str] = []
            disc_raw = results[1].strip()
            disc_raw = re.sub(r"^```(?:json)?\s*", "", disc_raw)
            disc_raw = re.sub(r"\s*```$", "", disc_raw)
            # Extract JSON object
            start = disc_raw.find("{")
            end = disc_raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                disc_raw = disc_raw[start:end + 1]
            disc_data = json.loads(disc_raw)
            genres = disc_data.get("input_genres", [])[:3]
        except Exception:
            genres = []

        for genre in genres:
            if len(deduped) == 3:
                break
            try:
                search_data = spotify.search_artist(f"genre:{genre}", limit=10)
                for artist_item in search_data.get("artists", {}).get("items", []):
                    if len(deduped) == 3:
                        break
                    artist_name = artist_item.get("name", "")
                    if artist_name.strip().lower() in seen_artists:
                        continue
                    artist_id = artist_item.get("id", "")
                    if not artist_id:
                        continue
                    albums_data = spotify.get_artist_albums(artist_id, limit=5)
                    for album_item in albums_data.get("items", []):
                        album_id = album_item.get("id", "")
                        if not album_id:
                            continue
                        try:
                            meta = spotify.get_album(album_id)
                            images = meta.get("images", [])
                            replacement = {
                                "title":         meta.get("name", album_item.get("name", "")),
                                "artist":        artist_name,
                                "release_year":  (meta.get("release_date", "") or "")[:4],
                                "album_art_url": images[0]["url"] if images else "",
                            }
                            seen_artists.add(artist_name.strip().lower())
                            deduped.append(replacement)
                            break
                        except Exception:
                            continue
            except Exception:
                continue

        recommendations = deduped[:3]
        if len(recommendations) != 3:
            return _structured_error(
                "Metadata Retrieval",
                "Could not find 3 recommendations from different artists. Please try again.",
            )

    # ── Execution summary ───────────────────────────────────────────────────
    total_time = sum(step_times)
    print(f"{GREEN}{'━' * 70}{RESET}")
    print(f"  {BOLD}Execution Summary{RESET}")
    print(f"{GREEN}{'━' * 70}{RESET}")
    print(f"  Total time: {total_time:.1f}s")
    for agent_def, dt in zip(AGENTS, step_times):
        bar_len = int(dt / total_time * 30) if total_time > 0 else 0
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"    {YELLOW}{agent_def['name']:30}{RESET} {bar} {dt:.1f}s")
    print(f"{GREEN}{'━' * 70}{RESET}\n")

    save_trace_log(album_name, results, step_times, total_time)

    return {"recommendations": recommendations}


# ── Trace logging ───────────────────────────────────────────────────────────


def save_trace_log(
    album_name: str,
    results: list[str],
    step_times: list[float],
    total_time: float,
) -> str:
    """Write a JSON trace log to backend/traces/ and return the file path."""
    traces_dir = os.path.join(os.path.dirname(__file__), "traces")
    os.makedirs(traces_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", album_name.lower())[:40]
    filename = f"{timestamp}_{slug}.json"

    steps = []
    for i, (agent_def, dt) in enumerate(zip(AGENTS, step_times)):
        steps.append({
            "step": i + 1,
            "name": agent_def["name"],
            "description": agent_def["description"],
            "execution_time_seconds": round(dt, 2),
            "tools_called": TOOL_LOG.get(agent_def["name"], []),
            "response": results[i][:500] if i < len(results) else "",
        })

    trace = {
        "timestamp": datetime.now().isoformat(),
        "input_album": album_name,
        "total_time_seconds": round(total_time, 2),
        "step_count": len(AGENTS),
        "tools_invoked": dict(TOOL_LOG),
        "steps": steps,
    }

    trace_path = os.path.join(traces_dir, filename)
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2, default=str)

    print(f"  {DIM}Trace log: {trace_path}{RESET}\n")
    return trace_path


# ── CLI entry point ─────────────────────────────────────────────────────────


def main() -> None:
    album = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Kind of Blue"
    result = run_pipeline(album)
    if "error" in result:
        print(f"\n{RED}Error in step '{result['error']['step']}': {result['error']['message']}{RESET}\n")
        sys.exit(1)
    print(f"\n{BOLD}Recommendations for '{album}':{RESET}")
    for i, rec in enumerate(result["recommendations"], 1):
        print(f"  {i}. {rec['title']} — {rec['artist']} ({rec['release_year']})")
    print()


if __name__ == "__main__":
    main()
