"""HTTPS backend for the live voice-call Telegram Mini App.

Serves mini_app/index.html and the voice endpoint the page talks to:

  GET  /            -> the Mini App page
  GET  /progress    -> the student progress page (mini_app/progress.html)
  POST /api/progress -> JSON {d, s, initData}: the bot-signed progress
                       payload (see progress_page.py), verified against
                       the signature and the initData user, returned as-is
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
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl

from flask import Flask, jsonify, request, send_file

from voice_call import (
    MAX_VOICE_BYTES,
    gemini_reply_text,
    gemini_understand,
    synthesize_speech,
)
from progress_page import verify_payload as verify_progress_payload

log = logging.getLogger("miniapp-server")
# httpx logs full request URLs at INFO; never let it write request lines
# (they historically carried the Gemini key in the query string).
logging.getLogger("httpx").disabled = True
logging.getLogger("httpcore").disabled = True

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_VOICE_BYTES + 1024 * 1024

INDEX = Path(__file__).parent / "mini_app" / "index.html"
PROGRESS_PAGE = Path(__file__).parent / "mini_app" / "progress.html"

# Tiny in-memory rate limits: per Telegram user (or IP), per minute and
# per day. The daily counter is also the server-side exchange counter:
# how many turns a student used today is decided here, never by the
# history the client sends (which it could simply clear).
_RATE = {}
RATE_LIMIT_PER_MINUTE = 20
DAILY_LIMIT = 60
_DAILY = {}  # key -> [utc_date_str, exchanges_today]
_RATE_LOCK = threading.Lock()
_last_cleanup = 0.0

# Only these audio types are forwarded to Gemini; anything else is refused.
ALLOWED_AUDIO_MIME = {
    "audio/webm", "audio/ogg", "audio/mp4",
    "audio/mpeg", "audio/wav", "audio/x-m4a",
}
# Fixed subject list; anything else is ignored (never interpolated into
# the prompt), so the subject field cannot be used for prompt injection.
ALLOWED_SUBJECTS = {
    "رياضيات", "عربي", "إنجليزي", "علوم متكاملة",
    "تاريخ", "جغرافيا", "فلسفة ومنطق", "محادثة حرة",
}
# Global cap on simultaneous Gemini/TTS work; excess requests get 429
# instead of piling up threads and burning quota in parallel.
_GEMINI_SEMAPHORE = threading.BoundedSemaphore(4)


def _cleanup_rate(now):
    """Drop stale rate-limit entries so the dicts cannot grow forever."""
    global _last_cleanup
    if now - _last_cleanup < 300:
        return
    _last_cleanup = now
    for key in [k for k, hits in _RATE.items()
                if not hits or now - hits[-1] >= 60]:
        del _RATE[key]
    today = datetime.now(timezone.utc).date().isoformat()
    for key in [k for k, v in _DAILY.items() if v[0] != today]:
        del _DAILY[key]


def _rate_ok(key):
    now = time.time()
    with _RATE_LOCK:
        _cleanup_rate(now)
        hits = [t for t in _RATE.get(key, []) if now - t < 60]
        if len(hits) >= RATE_LIMIT_PER_MINUTE:
            _RATE[key] = hits
            return False
        hits.append(now)
        _RATE[key] = hits
        return True


def _daily_exchange_ok(key):
    """Count one exchange server-side; False once today's cap is hit."""
    today = datetime.now(timezone.utc).date().isoformat()
    with _RATE_LOCK:
        _cleanup_rate(time.time())
        entry = _DAILY.get(key)
        if entry is None or entry[0] != today:
            entry = [today, 0]
            _DAILY[key] = entry
        if entry[1] >= DAILY_LIMIT:
            return False
        entry[1] += 1
        return True


def _clean_subject(raw):
    subject = str(raw or "").strip()
    return subject if subject in ALLOWED_SUBJECTS else None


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
        auth_date = int(pairs.get("auth_date", ""))
    except (TypeError, ValueError):
        return None
    # Fresh signatures only: no future-dated or stale (replayed) initData.
    if not 0 <= time.time() - auth_date <= 3600:
        return None
    try:
        user = json.loads(pairs.get("user", ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(user, dict):
        return None
    user_id = user.get("id")
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        return None
    return user


def _auth_user(init_data, what="المكالمة"):
    """(user_dict, error_response). Anonymous only in explicit local dev."""
    if os.getenv("MINIAPP_ALLOW_ANON", "").strip() == "1":
        return {}, None
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if not bot_token:
        return None, (jsonify({"error": "الخادم مش مضبوط: BOT_TOKEN ناقص"}), 503)
    user = validate_init_data(init_data, bot_token)
    if user is None:
        return None, (jsonify({"error": f"افتح {what} من جوه البوت في تيليجرام"}), 401)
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
    return jsonify({"ok": True})


@app.route("/progress")
def progress():
    return send_file(PROGRESS_PAGE)


@app.route("/api/progress", methods=["POST"])
def api_progress():
    """بيانات تقدم الطالب الموقّعة من البوت، بعد تحقق مزدوج.

    التوقيع يثبت إن البيانات جاية من البوت ومحدش عدّلها، وinitData
    يثبت مين اللي فاتح الصفحة، ولازم الاتنين يكونوا لنفس الطالب.
    """
    payload = request.get_json(silent=True) or {}
    user, error = _auth_user(payload.get("initData", ""), what="صفحتك")
    if error:
        return error
    if not _rate_ok("progress:" + str(user.get("id") or request.remote_addr)):
        return jsonify({"error": "استنى لحظة وجرّب تاني"}), 429
    data = verify_progress_payload(payload.get("d", ""), payload.get("s", ""))
    if data is None:
        return jsonify({
            "error": "الرابط ده انتهى أو مش سليم، افتح «📊 صفحتي» من البوت تاني",
        }), 403
    # Anonymous local dev has no initData user to match against.
    if user.get("id") and int(user["id"]) != data["uid"]:
        return jsonify({"error": "دي صفحة طالب تاني، افتح صفحتك من البوت"}), 403
    return jsonify(data)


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
    mime = (upload.mimetype or "").split(";")[0].strip().lower()
    if mime not in ALLOWED_AUDIO_MIME:
        return jsonify({"error": "نوع الصوت ده مش مدعوم"}), 415
    history = _clean_history(request.form.get("history", "[]"))
    if not _GEMINI_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "الخدمة مشغولة لحظة، جرّب تاني"}), 429
    try:
        if not _daily_exchange_ok(str(user.get("id") or request.remote_addr)):
            return jsonify({"error": "وصلت لحد مكالمات النهاردة، جرّب بكرة"}), 429
        try:
            transcript, reply = asyncio.run(gemini_understand(
                audio, mime, history,
                scenario=request.form.get("scenario"),
                subject=_clean_subject(request.form.get("subject")),
            ))
        except RuntimeError as exc:
            return _service_error(exc)
        audio_b64, audio_mime = _spoken(reply)
    finally:
        _GEMINI_SEMAPHORE.release()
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
    if not _GEMINI_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "الخدمة مشغولة لحظة، جرّب تاني"}), 429
    try:
        if not _daily_exchange_ok(str(user.get("id") or request.remote_addr)):
            return jsonify({"error": "وصلت لحد مكالمات النهاردة، جرّب بكرة"}), 429
        try:
            reply = asyncio.run(gemini_reply_text(
                text, history,
                scenario=payload.get("scenario"),
                subject=_clean_subject(payload.get("subject")),
            ))
        except RuntimeError as exc:
            return _service_error(exc)
        audio_b64, audio_mime = _spoken(reply)
    finally:
        _GEMINI_SEMAPHORE.release()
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
