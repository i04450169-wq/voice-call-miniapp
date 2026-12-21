"""Shared helpers for the Telegram admin bot and its submodules.

This module is the single home for configuration and small helpers that used
to live in telegram_admin_bot_elite.py. Submodules import from here instead of
from the main file, so importing a submodule no longer executes the whole
main module a second time (the bot runs as __main__).

No secrets are stored here; values come from environment variables only.
"""
import asyncio
import hmac
import logging
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("shared")

DB_PATH = os.getenv("DB_PATH") or str(Path(__file__).resolve().parent / "admin_bot.sqlite3")
ADMIN_IDS_RAW = os.getenv("ADMIN_IDS", "").strip()
VALID_ROLES = {"owner", "admin", "moderator"}


def parse_ids(raw: str) -> set[int]:
    result = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                result.add(int(part))
            except ValueError as exc:
                raise ValueError("ADMIN_IDS must contain numeric Telegram user IDs.") from exc
    return result


OWNER_IDS = parse_ids(ADMIN_IDS_RAW)


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


# Backwards-compatible alias: study code calls db(), everything else connect().
db = connect


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_action(actor_id: int, action: str, details: str = ""):
    with closing(connect()) as conn:
        conn.execute(
            "INSERT INTO audit_log(actor_id,action,details,created_at) VALUES(?,?,?,?)",
            (actor_id, action, details[:1000], now_iso()),
        )
        conn.commit()


def get_role(user_id: int) -> str | None:
    with closing(connect()) as conn:
        row = conn.execute("SELECT role FROM admins WHERE user_id=?", (user_id,)).fetchone()
    return row["role"] if row else None


def is_admin(user_id: int) -> bool:
    return get_role(user_id) in VALID_ROLES


def can_manage(user_id: int) -> bool:
    return get_role(user_id) in {"owner", "admin"}


def is_owner(user_id: int) -> bool:
    return get_role(user_id) == "owner" or user_id in OWNER_IDS


def mark_blocked(user_id: int):
    with closing(connect()) as conn:
        conn.execute("UPDATE users SET is_blocked=1 WHERE user_id=?", (user_id,))
        conn.commit()


# ---------------------------------------------------------------------------
# Unified broadcast plumbing
# ---------------------------------------------------------------------------
# One lock for every broadcast loop in the process, so two broadcasts can
# never run at the same time and double-send / trip Telegram flood limits.
broadcast_lock = asyncio.Lock()


def _retry_after_seconds(exc) -> float:
    delay = getattr(exc, "retry_after", 2)
    if hasattr(delay, "total_seconds"):
        delay = delay.total_seconds()
    try:
        return max(float(delay), 1.0)
    except (TypeError, ValueError):
        return 2.0


async def run_broadcast(user_ids, send_one, *, delay: float = 0.05,
                        on_forbidden=None, label: str = "broadcast"):
    """Send to many users safely.

    send_one(user_id) is an async callable performing the actual send.
    Serialized by broadcast_lock, small delay between messages, RetryAfter
    is waited out and retried, Forbidden marks the user (via on_forbidden,
    default mark_blocked) and other Telegram errors are counted, not raised.
    Returns (sent, failed).
    """
    from telegram.error import Forbidden, RetryAfter, TelegramError

    if on_forbidden is None:
        on_forbidden = mark_blocked
    sent = failed = 0
    async with broadcast_lock:
        for uid in user_ids:
            uid = int(uid)
            while True:
                try:
                    await send_one(uid)
                    sent += 1
                    break
                except RetryAfter as exc:
                    wait = _retry_after_seconds(exc) + 0.5
                    log.warning("%s: RetryAfter for user_id=%s, waiting %.1fs",
                                label, uid, wait)
                    await asyncio.sleep(wait)
                except Forbidden as exc:
                    try:
                        on_forbidden(uid)
                    except Exception:
                        log.exception("%s: on_forbidden failed for user_id=%s", label, uid)
                    failed += 1
                    log.warning("%s failed for user_id=%s reason=blocked error=%s",
                                label, uid, str(exc)[:300])
                    break
                except TelegramError as exc:
                    failed += 1
                    log.warning("%s failed for user_id=%s reason=%s error=%s",
                                label, uid, type(exc).__name__, str(exc)[:300])
                    break
                except Exception as exc:  # never let one user kill the loop
                    failed += 1
                    log.exception("%s failed for user_id=%s reason=%s",
                                  label, uid, type(exc).__name__)
                    break
            if delay:
                await asyncio.sleep(delay)
    return sent, failed


# ---------------------------------------------------------------------------
# HTTP API authentication (Flask helpers)
# ---------------------------------------------------------------------------

def api_key_ok(headers) -> bool:
    """True only when API_KEY is configured and the request presents it.

    Accepts `X-API-Key: <key>` or `Authorization: Bearer <key>`.
    Deny by default: no API_KEY in the environment means no access.
    """
    expected = os.getenv("API_KEY", "").strip()
    if not expected:
        return False
    presented = ""
    try:
        presented = (headers.get("X-API-Key") or "").strip()
        if not presented:
            auth = (headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                presented = auth[7:].strip()
    except Exception:
        return False
    return bool(presented) and hmac.compare_digest(presented, expected)


# ---------------------------------------------------------------------------
# Unified Telegram message style
# ---------------------------------------------------------------------------
# Telegram cannot colour message text.  The bot's "colour" therefore comes
# from a small, consistent visual language: one theme emoji/accent per area,
# HTML bold/italic/quote/code, a short divider, and restrained emoji.
# Every dynamic value passed to these helpers is HTML-escaped here, so names
# or database text containing <, > or & cannot break a styled message.
import html as _html

STYLE_THEMES = {
    "study": {"emoji": "📚", "accent": "🟦"},
    "progress": {"emoji": "📊", "accent": "🟩"},
    "play": {"emoji": "🔥", "accent": "🟧"},
    "community": {"emoji": "💬", "accent": "🟪"},
    "panel": {"emoji": "🎛️", "accent": "🟨"},
    "broadcast": {"emoji": "📣", "accent": "🟨"},
    "success": {"emoji": "✅", "accent": "🟩"},
    "warning": {"emoji": "⚠️", "accent": "🟧"},
    "home": {"emoji": "🏠", "accent": "🟦"},
}


def esc(value) -> str:
    """Escape a dynamic value for Telegram HTML parse mode."""
    return _html.escape("" if value is None else str(value), quote=False)


def style_divider(theme: str = "home") -> str:
    accent = STYLE_THEMES.get(theme, STYLE_THEMES["home"])["accent"]
    return f"{accent} ━━━━━━━━━━━━━━ {accent}"


def style_title(title, theme: str = "home", emoji: str | None = None) -> str:
    theme_data = STYLE_THEMES.get(theme, STYLE_THEMES["home"])
    icon = emoji if emoji is not None else theme_data["emoji"]
    prefix = f"{icon} " if icon else ""
    return f"{prefix}<b>{esc(title)}</b>"


def style_info(icon: str, label, value) -> str:
    return f"{icon} <b>{esc(label)}:</b> {esc(value)}"


def style_quote(text) -> str:
    return f"<blockquote>{esc(text)}</blockquote>"


def style_card(title, lines=(), *, theme: str = "home",
               emoji: str | None = None, footer=None) -> str:
    """Build a clean styled card.

    ``lines`` are already-safe HTML fragments (use style_info/style_quote or
    esc() for dynamic values).  The title and footer are escaped here.
    """
    parts = [style_title(title, theme, emoji), style_divider(theme)]
    parts.extend(str(line) for line in lines if str(line) != "")
    if footer:
        parts.append(style_quote(footer))
    return "\n".join(parts)


def style_prompt(title, body, *, theme: str = "home",
                 emoji: str | None = None) -> str:
    return style_card(title, [esc(body)], theme=theme, emoji=emoji)
