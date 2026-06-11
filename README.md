# What Should I Listen to Next?

A music discovery web app that takes an album you love and recommends three you haven't heard yet.

Built with a 5-agent sequential pipeline using [Strands](https://strandsagents.com/) on AWS Bedrock, the Spotify Web API, and a mid-century modern vinyl-inspired frontend.

![Screenshot placeholder](https://via.placeholder.com/800x400?text=What+Should+I+Listen+to+Next%3F)

## How it works

1. **Input Agent** (Haiku) — resolves your album input to a canonical Spotify ID, handling typos
2. **Discovery Agent** (Haiku) — finds related genres, artists, and playlist context via Spotify
3. **Selection Agent** (Sonnet) — curates three candidate albums from the discovery data
4. **Mainstream Check Agent** (Sonnet) — replaces any overly mainstream picks with lesser-known alternatives
5. **Output Agent** (Haiku) — fetches album art, title, artist, and release year from Spotify

Each recommendation comes from a different artist. Album metadata is fetched directly from Spotify using verified IDs — no hallucinated URLs.

## Prerequisites

- Python 3.11+
- A [Spotify Developer](https://developer.spotify.com/dashboard) app (Client Credentials flow)
- AWS account with Bedrock access to:
  - `us.anthropic.claude-3-haiku-20240307-v1:0`
  - `us.anthropic.claude-sonnet-4-20250514-v1:0`

## Setup

1. Clone the repo and navigate to the project folder:
   ```bash
   cd album-recommendations
   ```

2. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   cp .env.example .env
   ```
   ```
   SPOTIFY_CLIENT_ID=your_client_id
   SPOTIFY_CLIENT_SECRET=your_client_secret
   AWS_REGION=us-east-1
   AWS_ACCESS_KEY_ID=your_key
   AWS_SECRET_ACCESS_KEY=your_secret
   AWS_SESSION_TOKEN=your_session_token   # if using temporary credentials
   ```

4. Start the server:
   ```bash
   python backend/app.py
   ```

5. Open your browser to **http://127.0.0.1:5000**

## Running tests

Unit and property-based tests (no credentials needed):
```bash
python -m pytest backend/tests/ --ignore=backend/tests/test_integration.py -v
```

Integration tests (requires real credentials in `.env`):
```bash
python -m pytest backend/tests/test_integration.py -v -m integration
```

## Project structure

```
album-recommendations/
├── backend/
│   ├── app.py              Flask server — serves the frontend and POST /recommend
│   ├── pipeline.py         5-agent Strands pipeline
│   ├── spotify_client.py   Spotify Web API client (auth, retry, rate limiting)
│   ├── tools.py            @tool-decorated Strands wrappers for Spotify calls
│   ├── requirements.txt
│   └── tests/              Unit + property-based tests (Hypothesis)
├── frontend/
│   └── index.html          Single-page app with embedded CSS and JS
├── .env.example            Credential template
└── .gitignore
```

## Notes

- Spotify's Related Artists and Recommendations endpoints are deprecated for new apps (Nov 2024). Discovery uses `GET /v1/search`, `GET /v1/artists/{id}`, and `GET /v1/artists/{id}/albums` instead.
- The `popularity` field was removed from the Spotify API (Feb 2026). Mainstream evaluation relies on the Sonnet model's knowledge of the music landscape.
- Playlist co-occurrence: `GET /v1/search?type=playlist` returns playlist names and descriptions only under Client Credentials — full track lists require user authentication.

## Attribution

Music data provided by [Spotify](https://www.spotify.com). Powered by AWS Bedrock.
