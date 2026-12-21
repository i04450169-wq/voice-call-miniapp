"""HTTPS backend for the live voice-call Telegram Mini App.

Serves mini_app/index.html and the voice endpoint the page talks to:

  GET  /            -> the Mini App page
  GET  /health      -> {"ok": true}
  POST /api/voice   -> multipart: audio file + scenario + subject +
                       history (JSON) + initData (Telegram WebApp data)
                       returns {transcript, reply, audio_base64, audio_mime}
  POST /api/text    -> JSON {text, scenario, subject, history, initData}
                       returns {reply, audio_base64, audio_mime}

The student's audio goes to Gemini (same GEMINI_API_KEY as the bot) and the
reply is spoken back with edge-tts, reusing voice_call.py so the live call
and the voice-note call behave the same. No secret is stored in code: the
Gemini key and the bot token come from the environment only.

Auth: when BOT_TOKEN is set, every /api/* request must carry a valid
Telegram Mini App initData signature (HMAC-SHA256 with the bot token, the
documented Telegram check), so strangers cannot burn the Gemini quota.
For local testing only, MINIAPP_ALLOW_ANON=1 skips that check.

Run it anywhere that gives a public HTTPS URL, then set that URL as
MINI_APP_URL in the bot's environment and restart the bot:

  python miniapp_server.py            # PORT env, default 8080
  gunicorn miniapp_server:app         # if gunicorn is installed
"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import time
from pathlib import Path
from urllib.parse import parse_qsl

from flask import Flask, jsonify, request, send_file

from voice_call import (
    MAX_EXCHANGES,
    MAX_VOICE_BYTES,
    gemini_reply_text,
    gemini_understand,
    synthesize_speech,
)

log = logging.getLogger("miniapp-server")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_VOICE_BYTES + 1024 * 1024

INDEX = Path(__file__).parent / "mini_app" / "index.html"

# Tiny in-memory rate limit: per Telegram user (or IP), per minute.
_RATE = {}
RATE_LIMIT_PER_MINUTE = 20


def _rate_ok(key):
    now = time.time()
    hits = [t for t in _RATE.get(key, []) if now - t < 60]
    if len(hits) >= RATE_LIMIT_PER_MINUTE:
        _RATE[key] = hits
        return False
    hits.append(now)
    _RATE[key] = hits
    return True


def validate_init_data(init_data, bot_token):
    """Telegram Mini App initData check. Returns the user dict or None."""
    if not init_data or not bot_token:
        return None
    try:
        pairs = dict(parse_qsl(init_data, keep_blank_values=True))
    except ValueError:
        return None
    received = pairs.pop("hash", "")
    if not received:
        return None
    check = "\n".join(f"{k}={pairs[k]}" for k in sorted(pairs))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received):
        return None
    try:
        auth_date = int(pairs.get("auth_date", "0"))
    except ValueError:
        return None
    if auth_date and time.time() - auth_date > 24 * 3600:
        return None
    try:
        return json.loads(pairs.get("user", "{}")) or {}
    except ValueError:
        return {}


def _auth_user(init_data):
    """(user_dict, error_response). Anonymous only in explicit local dev."""
    if os.getenv("MINIAPP_ALLOW_ANON", "").strip() == "1":
        return {}, None
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if not bot_token:
        return None, (jsonify({"error": "الخادم مش مضبوط: BOT_TOKEN ناقص"}), 503)
    user = validate_init_data(init_data, bot_token)
    if user is None:
        return None, (jsonify({"error": "افتح المكالمة من جوه البوت في تيليجرام"}), 401)
    return user, None


def _clean_history(raw):
    try:
        items = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return []
    history = []
    for item in (items or [])[-6:]:
        if isinstance(item, dict):
            history.append({
                "user": str(item.get("user", ""))[:1000],
                "bot": str(item.get("bot", ""))[:1000],
            })
    return history


def _spoken(reply):
    audio = asyncio.run(synthesize_speech(reply))
    if not audio:
        return None, None
    # Gemini TTS returns WAV; the edge-tts fallback returns MP3.
    if audio[:4] == b"RIFF":
        mime = "audio/wav"
    elif audio[:4] == b"OggS":
        mime = "audio/ogg"
    else:
        mime = "audio/mpeg"
    return base64.b64encode(audio).decode("ascii"), mime


def _service_error(exc):
    if str(exc) == "no_key":
        return jsonify({"error": "المكالمة مش مفعّلة: GEMINI_API_KEY ناقص في الخادم"}), 503
    return jsonify({"error": "الخدمة وقعت لحظة، جرّب تتكلم تاني"}), 502


@app.route("/")
def index():
    return send_file(INDEX)


@app.route("/health")
def health():
    return jsonify({"ok": True, "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip())})


@app.route("/api/voice", methods=["POST"])
def api_voice():
    user, error = _auth_user(request.form.get("initData", ""))
    if error:
        return error
    if not _rate_ok(str(user.get("id") or request.remote_addr)):
        return jsonify({"error": "استنى لحظة وكمل"}), 429
    upload = request.files.get("audio")
    if upload is None:
        return jsonify({"error": "مفيش صوت وصل"}), 400
    audio = upload.read()
    if not audio or len(audio) > MAX_VOICE_BYTES:
        return jsonify({"error": "الصوت قصير أو طويل زيادة، جرّب تاني"}), 400
    mime = (upload.mimetype or "audio/webm").split(";")[0]
    history = _clean_history(request.form.get("history", "[]"))
    if len(history) >= MAX_EXCHANGES:
        return jsonify({"error": "وصلنا لحد المكالمة، اقفل وافتح واحدة جديدة"}), 429
    try:
        transcript, reply = asyncio.run(gemini_understand(
            audio, mime, history,
            scenario=request.form.get("scenario"),
            subject=request.form.get("subject"),
        ))
    except RuntimeError as exc:
        return _service_error(exc)
    audio_b64, audio_mime = _spoken(reply)
    return jsonify({
        "transcript": transcript,
        "reply": reply,
        "audio_base64": audio_b64,
        "audio_mime": audio_mime,
    })


@app.route("/api/text", methods=["POST"])
def api_text():
    payload = request.get_json(silent=True) or {}
    user, error = _auth_user(payload.get("initData", ""))
    if error:
        return error
    if not _rate_ok(str(user.get("id") or request.remote_addr)):
        return jsonify({"error": "استنى لحظة وكمل"}), 429
    text = str(payload.get("text", "")).strip()[:1000]
    if not text:
        return jsonify({"error": "اكتب سؤالك الأول"}), 400
    history = _clean_history(payload.get("history", []))
    try:
        reply = asyncio.run(gemini_reply_text(
            text, history,
            scenario=payload.get("scenario"),
            subject=payload.get("subject"),
        ))
    except RuntimeError as exc:
        return _service_error(exc)
    audio_b64, audio_mime = _spoken(reply)
    return jsonify({
        "reply": reply,
        "audio_base64": audio_b64,
        "audio_mime": audio_mime,
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    port = int(os.getenv("PORT", "8080"))
    log.info("Mini App server on 0.0.0.0:%s", port)
    app.run(host="0.0.0.0", port=port)
