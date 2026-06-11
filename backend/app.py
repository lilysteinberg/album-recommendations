"""Flask HTTP server for the album recommendations pipeline.

Exposes:
    GET  /          → serves frontend/index.html
    POST /recommend → { "album_name": "<string>" }
    GET  /health    → liveness check

Run:
    python app.py
"""

import os

from dotenv import load_dotenv

# Load .env from the project root (one level above backend/)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from pipeline import run_pipeline

# Serve static files from the sibling frontend/ directory
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

MAX_ALBUM_NAME_LENGTH = 200


@app.route("/", methods=["GET"])
def index():
    """Serve the frontend HTML page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    """Accept an album name and return three recommendations."""
    data = request.get_json(silent=True)

    if not data or not isinstance(data, dict):
        return jsonify({
            "error": {
                "step": "Input",
                "message": "Request body must be JSON with an 'album_name' field.",
            }
        }), 400

    album_name = data.get("album_name", "")

    if not isinstance(album_name, str) or not album_name.strip():
        return jsonify({
            "error": {
                "step": "Input",
                "message": "'album_name' must be a non-empty string.",
            }
        }), 400

    if len(album_name) > MAX_ALBUM_NAME_LENGTH:
        return jsonify({
            "error": {
                "step": "Input",
                "message": f"'album_name' must be {MAX_ALBUM_NAME_LENGTH} characters or fewer.",
            }
        }), 400

    result = run_pipeline(album_name.strip())
    # Both success and pipeline errors return HTTP 200 — the client inspects
    # the presence of "error" vs "recommendations" to determine outcome.
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    """Simple liveness check."""
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
